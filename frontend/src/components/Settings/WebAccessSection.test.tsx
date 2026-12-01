import { renderToStaticMarkup } from 'react-dom/server';
import { describe, it, expect } from 'vitest';
import { StatusPill, WebAccessSection } from './WebAccessSection';

describe('WebAccessSection', () => {
  it('renders all 4 status pill states cleanly', () => {
    const active = renderToStaticMarkup(
      <StatusPill status={{ state: 'searxng_active', label: 'SearXNG Active', reason: null }} />,
    );
    const fallback = renderToStaticMarkup(
      <StatusPill
        status={{ state: 'ddgs_fallback', label: 'Fallback: ddgs', reason: 'SearXNG down' }}
      />,
    );
    const unavailable = renderToStaticMarkup(
      <StatusPill
        status={{ state: 'unavailable', label: 'Search Unavailable', reason: 'No backend' }}
      />,
    );
    const offline = renderToStaticMarkup(
      <StatusPill status={{ state: 'offline', label: 'Offline', reason: null }} />,
    );

    expect(active).toContain('SearXNG Active');
    expect(fallback).toContain('Fallback: ddgs');
    expect(fallback).toContain('SearXNG down');
    expect(unavailable).toContain('Search Unavailable');
    expect(offline).toContain('Offline');
  });

  it('renders Web & Internet Access section heading', () => {
    const html = renderToStaticMarkup(<WebAccessSection />);
    expect(html).toContain('Web &amp; Internet Access');
  });
});
