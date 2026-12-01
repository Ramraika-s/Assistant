import { useState, type CSSProperties } from 'react';
import { Eye, EyeOff } from 'lucide-react';

export interface MessagingChannelField {
  key: string;
  label: string;
  placeholder: string;
  type?: 'text' | 'password';
  required?: boolean;
}

interface MessagingChannelFieldsProps {
  fields: MessagingChannelField[];
  values: Record<string, string>;
  onChange: (key: string, value: string) => void;
  inputStyle: CSSProperties;
}

/**
 * Shared messaging channel form fields with a visibility toggle for secret inputs
 * such as the Telegram Bot Token.
 */
export function MessagingChannelFields({
  fields,
  values,
  onChange,
  inputStyle,
}: MessagingChannelFieldsProps) {
  const [revealed, setRevealed] = useState<Record<string, boolean>>({});

  return (
    <>
      {fields.map((field) => {
        const isSecret = field.type === 'password';
        const isVisible = Boolean(revealed[field.key]);
        const effectiveType = isSecret && isVisible ? 'text' : field.type || 'text';

        return (
          <div key={field.key} style={{ marginBottom: 8 }}>
            <label
              style={{
                display: 'block',
                fontSize: 11,
                color: 'var(--color-text-secondary)',
                marginBottom: 3,
                fontWeight: 500,
              }}
            >
              {field.label}
              {field.required ? ' *' : ''}
            </label>
            <div style={{ position: 'relative' }}>
              <input
                type={effectiveType}
                value={values[field.key] || ''}
                onChange={(e) => onChange(field.key, e.target.value)}
                placeholder={field.placeholder}
                autoComplete="off"
                spellCheck={false}
                style={isSecret ? { ...inputStyle, paddingRight: 32 } : inputStyle}
              />
              {isSecret && (
                <button
                  type="button"
                  aria-label={`${isVisible ? 'Hide' : 'Show'} ${field.label}`}
                  title={isVisible ? `Hide ${field.label}` : `Show ${field.label}`}
                  onClick={() =>
                    setRevealed((prev) => ({
                      ...prev,
                      [field.key]: !prev[field.key],
                    }))
                  }
                  style={{
                    position: 'absolute',
                    right: 6,
                    top: '50%',
                    transform: 'translateY(-50%)',
                    background: 'transparent',
                    border: 'none',
                    padding: 4,
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: 'var(--color-text-secondary)',
                    cursor: 'pointer',
                  }}
                >
                  {isVisible ? <EyeOff size={14} /> : <Eye size={14} />}
                </button>
              )}
            </div>
          </div>
        );
      })}
    </>
  );
}
