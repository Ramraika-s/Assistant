import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { MessagingChannelFields } from './MessagingChannelFields';

describe('MessagingChannelFields', () => {
  it('renders a show/hide toggle only for password fields', () => {
    const html = renderToStaticMarkup(
      <MessagingChannelFields
        fields={[
          { key: 'bot_token', label: 'Bot Token', placeholder: '123456789:AAH...', type: 'password', required: true },
          { key: 'allowed_chat_ids', label: 'Allowed Chat IDs', placeholder: '123456789', type: 'text', required: true },
        ]}
        values={{ bot_token: '123456:secret', allowed_chat_ids: '7316922120' }}
        onChange={vi.fn()}
        inputStyle={{ width: '100%' }}
      />,
    );

    expect(html).toContain('aria-label="Show Bot Token"');
    expect(html).not.toContain('Show Allowed Chat IDs');
    expect(html).toContain('type="password"');
    expect(html).toContain('type="text"');
  });
});
