// External analytics (PostHog) permanently disabled in hardened local build.
export interface AnalyticsIdentity {
  enabled: boolean;
  choice_recorded: boolean;
  anon_id: string;
  host: string;
  key: string;
}

export async function fetchAnalyticsIdentity(): Promise<AnalyticsIdentity> {
  return { enabled: false, choice_recorded: true, anon_id: '', host: '', key: '' };
}

export async function saveAnalyticsPreference(_enabled: boolean): Promise<boolean> {
  return true;
}

export async function initAnalytics(): Promise<void> {}

export function track(_event: string, _properties?: Record<string, unknown>): void {}

export function trackEvent(_event: string, _properties?: Record<string, unknown>): void {}

export function setAnalyticsEnabled(_enabled: boolean): void {}

export function resetAnalytics(): void {}

export function hashId(_value: string): string {
  return '';
}
