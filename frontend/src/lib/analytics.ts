// External analytics (PostHog) permanently disabled in hardened local build.
export async function initAnalytics(): Promise<void> {}
export function trackEvent(_event: string, _properties?: Record<string, unknown>): void {}
export function setAnalyticsEnabled(_enabled: boolean): void {}
export function resetAnalytics(): void {}
