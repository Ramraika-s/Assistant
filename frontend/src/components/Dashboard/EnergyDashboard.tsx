import { useState, useEffect, useCallback } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { Zap, Activity, Thermometer, Hash, Cpu, Gauge } from 'lucide-react';
import { fetchEnergy, fetchTelemetry } from '../../lib/api';

interface EnergySample {
  timestamp: string;
  power_w: number;
  energy_j: number;
  model_id?: string;
  engine?: string;
}

interface EnergyData {
  total_energy_j?: number;
  energy_per_token_j?: number;
  avg_power_w?: number;
  total_requests?: number;
  total_tokens?: number;
  current_power_w?: number | null;
  cpu_temp_c?: number | null;
  gpu_temp_c?: number | null;
  sensor_label?: string;
  energy_method?: string;
  samples?: EnergySample[];
}

interface TelemetryStats {
  total_requests?: number;
  total_tokens?: number;
}

interface ChartPoint {
  time: string;
  power: number;
  model?: string;
}

function StatCard({
  icon: Icon,
  label,
  value,
  unit,
  sub,
}: {
  icon: typeof Zap;
  label: string;
  value: string;
  unit?: string;
  sub?: string;
}) {
  return (
    <div className="hud-panel p-4">
      <div className="flex items-center gap-2 mb-2">
        <Icon size={12} style={{ color: 'var(--color-accent)' }} />
        <span className="hud-label">{label}</span>
      </div>
      <div className="hud-mono text-2xl font-semibold truncate" style={{ color: 'var(--color-text)' }}>
        {value}
        {unit && (
          <span className="hud-label ml-1" style={{ fontSize: '0.625rem', letterSpacing: '0.18em' }}>
            {unit}
          </span>
        )}
      </div>
      {sub && (
        <div className="text-[11px] mt-1 truncate" style={{ color: 'var(--color-text-tertiary)' }}>
          {sub}
        </div>
      )}
    </div>
  );
}

export function EnergyDashboard() {
  const [scope, setScope] = useState<'session' | 'all'>('session');
  const [energy, setEnergy] = useState<EnergyData | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryStats | null>(null);
  const [chartData, setChartData] = useState<ChartPoint[]>([]);
  const [error, setError] = useState<string | null>(null);

  const fetchData = useCallback(async () => {
    try {
      const [energyRes, telRes] = await Promise.allSettled([
        fetchEnergy(scope).catch(() => null),
        fetchTelemetry(scope).catch(() => null),
      ]);

      if (energyRes.status === 'fulfilled' && energyRes.value) {
        const data = energyRes.value as EnergyData;
        setEnergy(data);
        if (data.samples) {
          setChartData(
            data.samples.map((s) => ({
              time: new Date(s.timestamp).toLocaleTimeString(),
              power: Math.round(s.power_w * 10) / 10,
              model: s.model_id,
            })),
          );
        }
        setError(null);
      }
      if (telRes.status === 'fulfilled' && telRes.value) {
        setTelemetry(telRes.value as TelemetryStats);
      }
    } catch {
      setError('Cannot connect to server');
    }
  }, [scope]);

  useEffect(() => {
    fetchData();
    const interval = setInterval(fetchData, 5000);
    return () => clearInterval(interval);
  }, [fetchData]);

  if (error || !energy) {
    return (
      <div className="hud-panel p-6">
        <h3 className="hud-label flex items-center gap-2 mb-4">
          <Zap size={12} style={{ color: 'var(--color-accent)' }} />
          Energy & Thermal Telemetry
        </h3>
        <div className="h-48 flex items-center justify-center text-sm" style={{ color: 'var(--color-text-tertiary)' }}>
          <span className="hud-mono">{error || 'awaiting telemetry stream…'}</span>
        </div>
      </div>
    );
  }

  const totalJ = energy.total_energy_j ?? 0;
  const energyDisplay =
    totalJ >= 1000
      ? { value: (totalJ / 1000).toFixed(2), unit: 'kJ' }
      : { value: totalJ.toFixed(1), unit: 'J' };

  const liveWatts =
    energy.current_power_w != null ? energy.current_power_w.toFixed(1) : '—';
  const cpuTemp =
    energy.cpu_temp_c != null ? energy.cpu_temp_c.toFixed(1) : '—';
  const gpuTemp =
    energy.gpu_temp_c != null ? energy.gpu_temp_c.toFixed(1) : '—';
  const totalRequests = telemetry?.total_requests ?? energy.total_requests ?? 0;
  const totalTokens = telemetry?.total_tokens ?? energy.total_tokens ?? 0;

  return (
    <div className="hud-panel p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div className="flex items-center gap-2.5">
          <h3 className="hud-label flex items-center gap-2">
            <Zap size={12} style={{ color: 'var(--color-accent)' }} />
            Energy & Thermal Telemetry
          </h3>
          <span
            className="text-[10px] font-mono px-2 py-0.5 rounded-full"
            style={{
              background: 'var(--color-bg-tertiary)',
              color: 'var(--color-text-secondary)',
              border: '1px solid var(--color-border)',
            }}
          >
            {energy.sensor_label || 'APU PPT (hwmon)'}
          </span>
        </div>

        <div
          className="inline-flex rounded-lg p-0.5 text-xs"
          style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
        >
          {(['session', 'all'] as const).map((mode) => (
            <button
              key={mode}
              type="button"
              onClick={() => setScope(mode)}
              className="px-2.5 py-1 rounded-md cursor-pointer transition-colors"
              style={{
                background: scope === mode ? 'var(--color-accent)' : 'transparent',
                color: scope === mode ? 'var(--color-on-accent)' : 'var(--color-text-secondary)',
              }}
            >
              {mode === 'session' ? 'Session' : 'All Time'}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-5">
        <StatCard
          icon={Zap}
          label="Total Energy"
          value={energyDisplay.value}
          unit={energyDisplay.unit}
        />
        <StatCard
          icon={Activity}
          label="Energy / Token"
          value={(energy.energy_per_token_j ?? 0).toFixed(3)}
          unit="J"
        />
        <StatCard
          icon={Gauge}
          label="Live Power"
          value={liveWatts}
          unit={energy.current_power_w != null ? 'W' : undefined}
          sub={`Avg ${(energy.avg_power_w ?? 0).toFixed(1)} W`}
        />
        <StatCard
          icon={Thermometer}
          label="CPU Temp"
          value={cpuTemp}
          unit={energy.cpu_temp_c != null ? '°C' : undefined}
          sub="k10temp"
        />
        <StatCard
          icon={Cpu}
          label="iGPU Temp"
          value={gpuTemp}
          unit={energy.gpu_temp_c != null ? '°C' : undefined}
          sub="amdgpu"
        />
        <StatCard
          icon={Hash}
          label="Chat Requests"
          value={String(totalRequests)}
        />
        <StatCard
          icon={Hash}
          label="Tokens Processed"
          value={formatNumber(totalTokens)}
        />
        <StatCard
          icon={Activity}
          label="Avg Power"
          value={(energy.avg_power_w ?? 0).toFixed(1)}
          unit="W"
        />
      </div>

      {/* Power History Chart */}
      {chartData.length > 0 ? (
        <div className="h-52">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
              <XAxis dataKey="time" tick={{ fontSize: 10, fill: 'var(--color-text-tertiary)' }} />
              <YAxis tick={{ fontSize: 10, fill: 'var(--color-text-tertiary)' }} unit="W" />
              <Tooltip
                contentStyle={{
                  background: 'var(--color-surface)',
                  border: '1px solid var(--color-border)',
                  borderRadius: 'var(--radius-md)',
                  fontSize: 12,
                  color: 'var(--color-text)',
                }}
              />
              <Line type="monotone" dataKey="power" stroke="var(--color-accent)" strokeWidth={2} dot={{ r: 2 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div
          className="h-28 rounded-lg flex items-center justify-center text-xs"
          style={{
            background: 'var(--color-bg-secondary)',
            border: '1px solid var(--color-border-subtle)',
            color: 'var(--color-text-tertiary)',
          }}
        >
          Send a local chat prompt to record power &amp; energy samples.
        </div>
      )}
    </div>
  );
}

function formatNumber(n: number): string {
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M';
  if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K';
  return String(n);
}
