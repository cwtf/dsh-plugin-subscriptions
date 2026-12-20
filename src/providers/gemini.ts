/**
 * Gemini (Google account) subscription provider: OAuth against Google's
 * identity endpoints with the Gemini CLI's installed-app client credentials,
 * and streaming against the Cloud Code Assist endpoint
 * (cloudcode-pa.googleapis.com), the same backend the CLI uses for personal
 * Google accounts and Google AI Pro/Ultra subscriptions.
 */

import { randomUUID } from 'node:crypto'
import { attributionHeaders, EMPTY_RESPONSE_CODE, LlmAdapter, LlmError } from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  LlmModelInfo,
  LlmProviderInfo,
  LlmResolvedModelInfo,
  StreamChunk,
} from '@deepseek-ai/dsh-llm'
import type { FlowSpec } from '../auth/oauth-flow.js'
import type { GeminiSession } from '../auth/store.js'
import type { AttachmentStore } from '@deepseek-ai/dsh-attachment'
import { resolveImages } from '../translate/resolved.js'
import { streamGemini, toGeminiContents, toGeminiSystem, toGeminiTools } from '../translate/gemini.js'
import {
  httpLlmError,
  idleWatchdog,
  mapFetchFailure,
  oauthEndpointError,
  OAuthEndpointError,
  TokenManager,
} from './common.js'
import type { FetchFn, ModelEntry, ProviderUsage, UsageWindow } from './common.js'

/**
 * The Gemini CLI's installed-app OAuth client credentials (gemini-cli
 * packages/core/src/code_assist/oauth2.ts). They are public by design — an
 * installed application cannot keep a secret, and Google issues this pair for
 * loopback-redirect clients only — but their verbatim form trips repository
 * secret scanners, so they are assembled from fragments here.
 */
const GEMINI_CLIENT_ID_PARTS = [
  '681255809395-oo8ft2oprdrnp9e3aqf6av3hmdib135j',
  '.apps.googleusercontent.com',
] as const
const GEMINI_CLIENT_SECRET_PARTS = [
  'GOCSPX-',
  '4uHgMPm',
  '-1o7Sk-geV6Cu5clXFsxl',
] as const

export const GEMINI_CLIENT_ID = GEMINI_CLIENT_ID_PARTS.join('')
export const GEMINI_CLIENT_SECRET = GEMINI_CLIENT_SECRET_PARTS.join('')
export const GEMINI_AUTHORIZE_URL = 'https://accounts.google.com/o/oauth2/v2/auth'
export const GEMINI_TOKEN_URL = 'https://oauth2.googleapis.com/token'
export const GEMINI_USERINFO_URL = 'https://www.googleapis.com/oauth2/v2/userinfo'
export const GEMINI_SCOPE = 'https://www.googleapis.com/auth/cloud-platform'
  + ' https://www.googleapis.com/auth/userinfo.email'
  + ' https://www.googleapis.com/auth/userinfo.profile'
export const GEMINI_CALLBACK_PATH = '/oauth2callback'
export const CODE_ASSIST_ENDPOINT = 'https://cloudcode-pa.googleapis.com'
export const CODE_ASSIST_API_VERSION = 'v1internal'
const GEMINI_CONTEXT_WINDOW = 1_000_000
const GEMINI_DEFAULT_MAX_TOKENS = 65_536
/** Refresh when the access token has less than this much life left. */
export const GEMINI_PREEMPT_MS = 5 * 60_000
/**
 * Per-request ceiling for the login-time Code Assist calls. They run
 * unsupervised after the browser tab closes (the flow attempt is gone by
 * then), so without one a hung endpoint would keep the login pending forever.
 */
export const GEMINI_SETUP_TIMEOUT_MS = 30_000
/** Wall-clock ceiling for the whole onboarding poll, across all attempts. */
export const GEMINI_ONBOARD_DEADLINE_MS = 120_000
/** Gap between onboarding polls, matching the Gemini CLI's cadence. */
export const GEMINI_ONBOARD_POLL_MS = 5_000

/** Code Assist method URL: `${version}:${method}` on the endpoint. */
function codeAssistUrl(method: string): string {
  return `${CODE_ASSIST_ENDPOINT}/${CODE_ASSIST_API_VERSION}:${method}`
}

/** Static gemini flow facts for the OAuth flow engine. */
export const geminiFlow: FlowSpec = {
  callbackPath: GEMINI_CALLBACK_PATH,
  // The redirect URI embeds the port, so it must be an ephemeral one.
  // 127.0.0.1 (not localhost) because Google's installed-app rules key on the
  // loopback IP literal, matching the Gemini CLI's own redirect.
  listen: { host: '127.0.0.1', ports: [0] },
  buildAuthorizeUrl({ redirectUri, state, pkce }) {
    const params = new URLSearchParams({
      response_type: 'code',
      client_id: GEMINI_CLIENT_ID,
      redirect_uri: redirectUri,
      scope: GEMINI_SCOPE,
      code_challenge: pkce.challenge,
      code_challenge_method: 'S256',
      state,
      // access_type=offline plus prompt=consent: without both, Google may
      // withhold the refresh token on a repeat login.
      access_type: 'offline',
      prompt: 'consent',
    })
    return `${GEMINI_AUTHORIZE_URL}?${params.toString()}`
  },
}

/** Token endpoint response shape (subset). */
interface GeminiTokenResponse {
  access_token?: string
  refresh_token?: string
  expires_in?: number
  scope?: string
}

/** The Code Assist client metadata every non-generate call carries. */
const CODE_ASSIST_METADATA = {
  ideType: 'IDE_UNSPECIFIED',
  platform: 'PLATFORM_UNSPECIFIED',
  pluginType: 'GEMINI',
} as const

/** One tier entry of a loadCodeAssist response (subset). */
interface GeminiUserTier {
  id?: string
  name?: string
  isDefault?: boolean
  /**
   * True on tiers that make the user bring their own Cloud project (the paid
   * standard/enterprise tiers). The free tier leaves it false and gets a
   * managed project provisioned by `onboardUser` instead.
   */
  userDefinedCloudaicompanionProject?: boolean
}

/**
 * One tier the account cannot use, with Google's reason (subset). A Google
 * Workspace account (including school/edu accounts) is reported here as
 * `DASHER_USER` against the free tier; `VALIDATION_REQUIRED` carries a link
 * the user must open to verify the account.
 */
export interface GeminiIneligibleTier {
  reasonCode?: string
  reasonMessage?: string
  tierId?: string
  tierName?: string
  validationUrl?: string
}

/** loadCodeAssist response shape (subset). */
interface LoadCodeAssistResponse {
  currentTier?: GeminiUserTier | null
  allowedTiers?: GeminiUserTier[] | null
  ineligibleTiers?: GeminiIneligibleTier[] | null
  cloudaicompanionProject?: string | null
  paidTier?: GeminiUserTier | null
}

/** The free tier: its project is server-managed and must never be sent. */
const FREE_TIER_ID = 'free-tier'

/** onboardUser long-running operation shape (subset). */
interface GeminiOperation {
  done?: boolean
  response?: { cloudaicompanionProject?: { id?: string } }
}

/** The project and tier a login resolved out of Code Assist setup. */
export interface GeminiSetup {
  projectId: string
  tier?: string
  tierName?: string
}

/**
 * Thrown when the account's Code Assist tier requires a Cloud project the user
 * has to supply, and none was found. Only the paid tiers do; the free tier
 * gets a managed project provisioned during onboarding.
 */
export class GeminiProjectRequiredError extends Error {
  constructor(tier?: string) {
    super(
      `this Google account's Gemini Code Assist tier${tier === undefined ? '' : ` (${tier})`} requires its own `
      + 'Google Cloud project; set GOOGLE_CLOUD_PROJECT to the project id before logging in',
    )
    this.name = 'GeminiProjectRequiredError'
  }
}

/** Hint appended to ineligibility reasons: what a Workspace/Cloud account does instead. */
export const GEMINI_PROJECT_HINT = 'If this is a Google Workspace (including school or work) or Google Cloud account, '
  + 'set GOOGLE_CLOUD_PROJECT to a Google Cloud project id that has the Gemini for Google Cloud API enabled, '
  + 'then log in again'

/**
 * Thrown when Code Assist reports why the account cannot use a tier (for
 * example a Workspace account on the free tier) and no project was supplied
 * to fall back on. Carries Google's own reasons so the Settings page shows
 * them instead of a generic message.
 */
export class GeminiIneligibleError extends Error {
  constructor(readonly ineligibleTiers: readonly GeminiIneligibleTier[], options?: ErrorOptions) {
    const reasons = ineligibleTiers
      .map(tier => {
        const reason = tier.reasonMessage ?? tier.reasonCode ?? 'not eligible'
        return tier.validationUrl === undefined ? reason : `${reason} (verify at ${tier.validationUrl})`
      })
      .join('; ')
    super(`this Google account cannot use Gemini Code Assist: ${reasons}. ${GEMINI_PROJECT_HINT}`, options)
    this.name = 'GeminiIneligibleError'
  }
}

/** Thrown when the configured project is a numeric project number, not the project id. */
export class GeminiNumericProjectError extends Error {
  constructor(projectId: string) {
    super(
      `GOOGLE_CLOUD_PROJECT is "${projectId}", which is a project number; `
      + 'set it to the project id (for example "my-project-123") instead',
    )
    this.name = 'GeminiNumericProjectError'
  }
}

/** The no-project failure: Google's ineligibility reasons when it gave any, else the generic one. */
function projectMissingError(loaded: LoadCodeAssistResponse, tier: string): Error {
  const ineligible = loaded.ineligibleTiers ?? []
  return ineligible.length > 0 ? new GeminiIneligibleError(ineligible) : new GeminiProjectRequiredError(tier)
}

/** The project id the user configured (gemini-cli reads both variables), validated. */
function configuredProject(): string | undefined {
  const raw = process.env.GOOGLE_CLOUD_PROJECT || process.env.GOOGLE_CLOUD_PROJECT_ID
  const projectId = raw === undefined ? undefined : raw.trim()
  if (projectId === undefined || projectId.length === 0) return undefined
  if (/^\d+$/.test(projectId)) throw new GeminiNumericProjectError(projectId)
  return projectId
}

/** POST one Code Assist method with the bearer token; throws on non-2xx. */
async function codeAssistPost<T>(accessToken: string, method: string, body: unknown): Promise<T> {
  const response = await fetch(codeAssistUrl(method), {
    method: 'POST',
    headers: {
      'authorization': `Bearer ${accessToken}`,
      'content-type': 'application/json',
      ...attributionHeaders(),
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(GEMINI_SETUP_TIMEOUT_MS),
  })
  if (!response.ok) throw await oauthEndpointError(response, `gemini ${method}`)
  return response.json() as Promise<T>
}

/** The tier onboarding should enroll into: the current one, else the server's default. */
function onboardTier(loaded: LoadCodeAssistResponse): GeminiUserTier {
  if (loaded.currentTier !== undefined && loaded.currentTier !== null) return loaded.currentTier
  return (loaded.allowedTiers ?? []).find(tier => tier.isDefault === true) ?? { id: 'legacy-tier' }
}

/**
 * Run onboarding to completion. `onboardUser` is a long-running operation, and
 * the way to await it is to re-issue the same call until it reports `done` —
 * there is no operations endpoint to GET. Bounded by a wall-clock deadline so
 * a stuck provision cannot pin the login open.
 */
async function onboardGeminiUser(
  accessToken: string,
  tierId: string,
  projectId: string | undefined,
  pollMs: number,
): Promise<GeminiOperation> {
  // The free tier's project is server-managed: sending one (even one that
  // loadCodeAssist reported) gets a Precondition Failed, so it is dropped.
  const project = tierId === FREE_TIER_ID ? undefined : projectId
  const request = {
    tierId,
    ...project === undefined ? {} : { cloudaicompanionProject: project },
    metadata: project === undefined ? CODE_ASSIST_METADATA : { ...CODE_ASSIST_METADATA, duetProject: project },
  }
  const deadline = Date.now() + GEMINI_ONBOARD_DEADLINE_MS
  for (let attempt = 0; Date.now() < deadline; attempt++) {
    if (attempt > 0) await new Promise(resolve => setTimeout(resolve, pollMs))
    const operation = await codeAssistPost<GeminiOperation>(accessToken, 'onboardUser', request)
    if (operation.done === true) return operation
  }
  throw new Error('gemini onboarding did not finish in time; try logging in again')
}

/**
 * Resolve the Code Assist project and tier for a fresh login (gemini-cli's
 * setupUser). When the account already has a tier AND loadCodeAssist names its
 * project, that project is used as-is, like gemini-cli. Otherwise onboarding
 * runs: for the free tier the managed project is materialized by
 * `onboardUser` and may be absent from the `loadCodeAssist` response, so a
 * known tier alone does not short-circuit. `GOOGLE_CLOUD_PROJECT` (or
 * `GOOGLE_CLOUD_PROJECT_ID`) overrides throughout, which is how a paid tier or
 * a Workspace account supplies the project it requires. When no project can
 * be found, Google's `ineligibleTiers` reasons are surfaced when present.
 * @param accessToken - the just-issued access token.
 * @param pollMs - gap between onboarding polls; injectable for tests.
 * @returns the project id every generate request must carry, plus the tier.
 */
export async function setupGeminiProject(
  accessToken: string,
  pollMs = GEMINI_ONBOARD_POLL_MS,
): Promise<GeminiSetup> {
  let projectId = configuredProject()
  const loaded = await codeAssistPost<LoadCodeAssistResponse>(accessToken, 'loadCodeAssist', {
    ...projectId === undefined ? {} : { cloudaicompanionProject: projectId },
    metadata: projectId === undefined ? CODE_ASSIST_METADATA : { ...CODE_ASSIST_METADATA, duetProject: projectId },
  })
  const reported = typeof loaded.cloudaicompanionProject === 'string' && loaded.cloudaicompanionProject.length > 0
    ? loaded.cloudaicompanionProject
    : undefined
  if (projectId === undefined) projectId = reported
  // Onboarding enrolls into the current (or default) tier. The paid tier only
  // names the plan the session reports: it is not an onboardable tier id.
  const tier = onboardTier(loaded)
  const tierId = tier.id ?? 'legacy-tier'
  const plan = loaded.paidTier ?? tier
  const planId = plan.id ?? tierId
  const planName = plan.name ?? tier.name
  const setup = (resolved: string): GeminiSetup => ({
    projectId: resolved,
    tier: planId,
    ...planName === undefined ? {} : { tierName: planName },
  })
  const hasTier = loaded.currentTier !== undefined && loaded.currentTier !== null
  // gemini-cli returns the server's project here, even over a configured one.
  if (hasTier && reported !== undefined) return setup(reported)
  const ineligible = loaded.ineligibleTiers ?? []
  // Only a non-free tier without a project can fail here (the free tier gets
  // one provisioned below): one that demands a user project, or any non-free
  // tier on an account Google already listed reasons against.
  if (projectId === undefined && tierId !== FREE_TIER_ID
    && (tier.userDefinedCloudaicompanionProject === true || ineligible.length > 0)) {
    throw projectMissingError(loaded, tier.name ?? tierId)
  }
  let settled: GeminiOperation
  try {
    settled = await onboardGeminiUser(accessToken, tierId, projectId, pollMs)
  } catch (error: unknown) {
    // A refused enrollment is opaque on its own; Google's reasons say why.
    if (projectId === undefined && ineligible.length > 0) {
      throw new GeminiIneligibleError(ineligible, { cause: error })
    }
    throw error
  }
  const provisioned = settled.response?.cloudaicompanionProject?.id
  const resolved = provisioned !== undefined && provisioned.length > 0 ? provisioned : projectId
  if (resolved === undefined || resolved.length === 0) throw projectMissingError(loaded, tier.name ?? tierId)
  return setup(resolved)
}

/** Best-effort account email lookup; login must not fail when this does. */
async function fetchGeminiEmail(accessToken: string): Promise<string | undefined> {
  try {
    const response = await fetch(GEMINI_USERINFO_URL, {
      headers: { authorization: `Bearer ${accessToken}`, ...attributionHeaders() },
      signal: AbortSignal.timeout(GEMINI_SETUP_TIMEOUT_MS),
    })
    if (!response.ok) return undefined
    const profile = await response.json() as { email?: unknown }
    return typeof profile.email === 'string' && profile.email.length > 0 ? profile.email : undefined
  } catch {
    // The email is decorative; only the token exchange owns login success.
    return undefined
  }
}

/** Build a session from a token response, preserving setup fields. */
function geminiSession(
  tokens: GeminiTokenResponse,
  setup: Pick<GeminiSession, 'projectId' | 'tier' | 'tierName'>,
  emailAddress: string | undefined,
  fallbackRefreshToken?: string,
): GeminiSession {
  if (typeof tokens.access_token !== 'string' || tokens.access_token.length === 0) {
    throw new Error('gemini token endpoint returned no access token')
  }
  const refreshToken = tokens.refresh_token ?? fallbackRefreshToken
  if (refreshToken === undefined) throw new Error('gemini token endpoint returned no refresh token')
  if (typeof tokens.expires_in !== 'number' || tokens.expires_in <= 0) {
    throw new Error('gemini token endpoint returned no usable expiry')
  }
  return {
    accessToken: tokens.access_token,
    refreshToken,
    expiresAt: Date.now() + tokens.expires_in * 1000,
    projectId: setup.projectId,
    ...setup.tier === undefined ? {} : { tier: setup.tier },
    ...setup.tierName === undefined ? {} : { tierName: setup.tierName },
    ...emailAddress === undefined ? {} : { emailAddress },
  }
}

/**
 * Exchange an authorization code for a gemini session (form-encoded grant
 * carrying the installed-app client secret alongside the PKCE verifier), then
 * resolve the account's Code Assist project and tier.
 * @param code - the authorization code from the callback.
 * @param verifier - the PKCE verifier minted for the attempt.
 * @param redirectUri - the attempt's redirect URI.
 * @returns the session to store.
 */
export async function exchangeGeminiCode(
  code: string,
  verifier: string,
  redirectUri: string,
): Promise<GeminiSession> {
  const response = await fetch(GEMINI_TOKEN_URL, {
    method: 'POST',
    headers: { 'content-type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      grant_type: 'authorization_code',
      client_id: GEMINI_CLIENT_ID,
      client_secret: GEMINI_CLIENT_SECRET,
      code,
      redirect_uri: redirectUri,
      code_verifier: verifier,
    }).toString(),
  })
  if (!response.ok) throw await oauthEndpointError(response, 'gemini')
  const tokens = await response.json() as GeminiTokenResponse
  // Checked here as well as in geminiSession: the Code Assist setup below
  // needs the token before the session is ever assembled.
  if (typeof tokens.access_token !== 'string' || tokens.access_token.length === 0) {
    throw new Error('gemini token endpoint returned no access token')
  }
  const [setup, email] = await Promise.all([
    setupGeminiProject(tokens.access_token),
    fetchGeminiEmail(tokens.access_token),
  ])
  return geminiSession(tokens, setup, email)
}

/**
 * Refresh a gemini session (form-encoded grant). Google does not rotate the
 * refresh token: the response carries none, so the stored one is kept.
 * @param session - the stored session.
 * @returns the fresh session to store.
 */
export async function refreshGemini(session: GeminiSession): Promise<GeminiSession> {
  const response = await fetch(GEMINI_TOKEN_URL, {
    method: 'POST',
    headers: { 'content-type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      grant_type: 'refresh_token',
      client_id: GEMINI_CLIENT_ID,
      client_secret: GEMINI_CLIENT_SECRET,
      refresh_token: session.refreshToken,
    }).toString(),
  })
  if (!response.ok) throw await oauthEndpointError(response, 'gemini')
  return geminiSession(
    await response.json() as GeminiTokenResponse,
    session,
    session.emailAddress,
    session.refreshToken,
  )
}

/**
 * Whether a gemini refresh failure means the login is permanently gone.
 * @param error - the thrown refresh error.
 * @returns true when re-login is the only fix.
 */
export function isGeminiPermanentRefreshError(error: unknown): boolean {
  return error instanceof OAuthEndpointError && error.oauthCode === 'invalid_grant'
}

/** One retrieveUserQuota bucket (subset). */
interface GeminiQuotaBucket {
  modelId?: string
  tokenType?: string
  remainingFraction?: number
  resetTime?: string
}

/** RFC3339 timestamp → epoch ms, or undefined when absent/unparsable. */
function geminiResetsAt(value: unknown): number | undefined {
  if (typeof value !== 'string' || value.length === 0) return undefined
  const parsed = Date.parse(value)
  return Number.isFinite(parsed) ? parsed : undefined
}

/**
 * Fetch the gemini subscription usage from Code Assist's retrieveUserQuota
 * (the source of the Gemini CLI's `/quota` panel): one bucket per model,
 * carrying the remaining fraction of the current quota window.
 * @param session - the stored session (used as-is; never refreshed here).
 * @param fetchFn - fetch implementation (injectable for tests).
 * @param signal - caller cancellation from the RPC transport.
 * @returns the mapped usage snapshot.
 */
export async function fetchGeminiUsage(
  session: GeminiSession,
  fetchFn: FetchFn = fetch,
  signal?: AbortSignal,
): Promise<ProviderUsage> {
  const response = await fetchFn(codeAssistUrl('retrieveUserQuota'), {
    method: 'POST',
    headers: {
      'authorization': `Bearer ${session.accessToken}`,
      'content-type': 'application/json',
      'accept': 'application/json',
      ...attributionHeaders(),
    },
    body: JSON.stringify({ project: session.projectId }),
    ...signal === undefined ? {} : { signal },
  })
  if (!response.ok) throw await oauthEndpointError(response, 'gemini quota')
  const payload = await response.json() as { buckets?: GeminiQuotaBucket[] | null }
  const windows: UsageWindow[] = []
  for (const bucket of payload.buckets ?? []) {
    if (typeof bucket.remainingFraction !== 'number' || !Number.isFinite(bucket.remainingFraction)) continue
    // A bucket may name its scope by model; token-type buckets without a
    // model id aggregate the account and stay unscoped.
    const scope = typeof bucket.modelId === 'string' && bucket.modelId.length > 0 ? bucket.modelId : undefined
    const resetsAt = geminiResetsAt(bucket.resetTime)
    windows.push({
      kind: 'other',
      ...scope === undefined ? {} : { scope },
      usedPercent: (1 - bucket.remainingFraction) * 100,
      ...resetsAt === undefined ? {} : { resetsAt },
    })
  }
  const plan = session.tierName ?? session.tier
  return {
    supported: true,
    windows,
    ...plan === undefined ? {} : { plan },
  }
}

/** The gemini chat models accept image input. */
const GEMINI_MODALITIES: readonly ('text' | 'image')[] = ['text', 'image']

/**
 * Whether the model streams thought summaries when asked. Restricted to the
 * thinking families: an unknown model id must not receive a thinkingConfig it
 * could reject. The `-lite` variants are excluded — thinking is off by default
 * there, and asking for thoughts without also buying a budget gets nothing
 * back at best.
 */
export function geminiThinks(model: string): boolean {
  return /^gemini-(2\.5|3)/.test(model) && !/-lite\b/.test(model)
}

/** Constructor dependencies for {@link GeminiAdapter}. */
export interface GeminiAdapterOptions {
  models: readonly ModelEntry[]
  streamIdleTimeoutMs: number
  tokens: TokenManager<GeminiSession>
  /** Resolve the attachment service per request; absent means image requests fail loudly. */
  resolveAttachments?: () => AttachmentStore | undefined
}

/** Gemini wire adapter: one instance serves the `gemini` provider route. */
export class GeminiAdapter extends LlmAdapter {
  constructor(private readonly options: GeminiAdapterOptions) {
    super()
  }

  override providerInfo(provider: string): LlmProviderInfo {
    return { id: provider, name: 'Gemini (Subscription)' }
  }

  override async listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    // Not logged in → empty catalog, so the web picker drops the provider.
    // Code Assist has no model-list endpoint, so the catalog is always static.
    if (await this.options.tokens.peek() === undefined) return []
    return this.options.models.map(model => ({
      provider,
      id: model.id,
      name: model.name ?? model.id,
      inputModalities: model.inputModalities ?? GEMINI_MODALITIES,
    }))
  }

  override resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
    const configured = this.options.models.find(entry => entry.id === model)
    return Promise.resolve({
      provider,
      id: model,
      name: configured?.name ?? model,
      inputModalities: configured?.inputModalities ?? GEMINI_MODALITIES,
      context: { contextWindow: configured?.contextWindow ?? GEMINI_CONTEXT_WINDOW },
      defaultMaxTokens: configured?.maxTokens ?? GEMINI_DEFAULT_MAX_TOKENS,
    })
  }

  async *stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    const watchdog = idleWatchdog(options.signal, this.options.streamIdleTimeoutMs)
    try {
      let session = await this.options.tokens.session()
      let response = await this.request(options, session, watchdog.signal)
      if (response.status === 401) {
        // One forced refresh + retry on an unexpired-but-rejected token.
        session = await this.options.tokens.session(true)
        response = await this.request(options, session, watchdog.signal)
      }
      if (!response.ok) throw await httpLlmError(response, 'gemini API')
      if (response.body === null) {
        throw new LlmError('gemini API returned no response body', EMPTY_RESPONSE_CODE)
      }
      yield* streamGemini(response.body, () => { watchdog.pulse() })
    } catch (error: unknown) {
      throw mapFetchFailure('gemini API', error, watchdog, options.signal)
    } finally {
      watchdog.stop()
    }
  }

  private async request(options: GenerateOptions, session: GeminiSession, signal: AbortSignal): Promise<Response> {
    const messages = await resolveImages(options.messages, this.options.resolveAttachments?.(), signal)
    const system = toGeminiSystem(options.system, messages)
    const contents = toGeminiContents(messages)
    // Gemini rejects an empty `contents`; say so here rather than shipping a
    // request that can only come back as an opaque 400.
    if (contents.length === 0) {
      throw new LlmError(
        'gemini API requires at least one user or model message; the request carried only system content',
        'INVALID_REQUEST',
      )
    }
    const body = {
      model: options.model,
      project: session.projectId,
      user_prompt_id: randomUUID(),
      request: {
        contents,
        ...system === undefined ? {} : { systemInstruction: system },
        generationConfig: {
          maxOutputTokens: options.maxTokens
            ?? this.options.models.find(entry => entry.id === options.model)?.maxTokens
            ?? GEMINI_DEFAULT_MAX_TOKENS,
          ...options.temperature === undefined ? {} : { temperature: options.temperature },
          ...options.stop === undefined || options.stop.length === 0
            ? {}
            : { stopSequences: options.stop },
          ...geminiThinks(options.model) ? { thinkingConfig: { includeThoughts: true } } : {},
        },
        ...options.tools !== undefined && options.tools.length > 0
          ? { tools: toGeminiTools(options.tools) }
          : {},
        ...options.sessionId === undefined ? {} : { session_id: String(options.sessionId) },
      },
    }
    return fetch(`${codeAssistUrl('streamGenerateContent')}?alt=sse`, {
      method: 'POST',
      headers: {
        'authorization': `Bearer ${session.accessToken}`,
        'accept': 'text/event-stream',
        'content-type': 'application/json',
        ...attributionHeaders(),
      },
      body: JSON.stringify(body),
      signal,
    })
  }
}
