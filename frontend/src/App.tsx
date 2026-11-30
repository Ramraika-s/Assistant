import { useEffect } from 'react';
import { Routes, Route, Navigate } from 'react-router';
import { Layout } from './components/Layout';
import { ChatPage } from './pages/ChatPage';
import { DashboardPage } from './pages/DashboardPage';
import { SettingsPage } from './pages/SettingsPage';
import { AgentsPage } from './pages/AgentsPage';
import { DataSourcesPage } from './pages/DataSourcesPage';
import { LogsPage } from './pages/LogsPage';
import { CommandPalette } from './components/CommandPalette';
import { Toaster } from './components/ui/sonner';
import { useAppStore } from './lib/store';
import { fetchAllAvailableModels, fetchServerInfo, fetchSavings } from './lib/api';

export default function App() {
  const setModels = useAppStore((s) => s.setModels);
  const setModelsLoading = useAppStore((s) => s.setModelsLoading);
  const setServerInfo = useAppStore((s) => s.setServerInfo);
  const setSavings = useAppStore((s) => s.setSavings);
  const settings = useAppStore((s) => s.settings);
  const commandPaletteOpen = useAppStore((s) => s.commandPaletteOpen);
  const setCommandPaletteOpen = useAppStore((s) => s.setCommandPaletteOpen);
  const toggleSystemPanel = useAppStore((s) => s.toggleSystemPanel);
  const syncConversationsFromServer = useAppStore((s) => s.syncConversationsFromServer);
  const connectConversationEvents = useAppStore((s) => s.connectConversationEvents);

  // Sync server-side conversations.db and subscribe to SSE event hub
  useEffect(() => {
    syncConversationsFromServer().catch(() => {});
    const disconnect = connectConversationEvents();
    return () => {
      disconnect();
    };
  }, [syncConversationsFromServer, connectConversationEvents]);

  // Apply theme class to <html>
  useEffect(() => {
    const root = document.documentElement;
    root.classList.remove('dark', 'light');
    if (settings.theme === 'dark') root.classList.add('dark');
    else if (settings.theme === 'light') root.classList.add('light');
  }, [settings.theme]);

  // Load available models
  useEffect(() => {
    let cancelled = false;
    const loadModels = () => {
      setModelsLoading(true);
      fetchAllAvailableModels()
        .then((m) => {
          if (!cancelled) setModels(m);
        })
        .catch(() => {})
        .finally(() => {
          if (!cancelled) setModelsLoading(false);
        });
    };
    loadModels();
    window.addEventListener('openjarvis-auth-updated', loadModels);
    return () => {
      cancelled = true;
      window.removeEventListener('openjarvis-auth-updated', loadModels);
    };
  }, [setModels, setModelsLoading]);

  // Fetch server info
  useEffect(() => {
    const loadInfo = () => {
      fetchServerInfo().then(setServerInfo).catch(() => {});
    };
    loadInfo();
    window.addEventListener('openjarvis-auth-updated', loadInfo);
    return () => window.removeEventListener('openjarvis-auth-updated', loadInfo);
  }, [setServerInfo]);

  // Poll session stats/savings
  useEffect(() => {
    const refresh = () =>
      fetchSavings()
        .then((data) => {
          setSavings(data);
        })
        .catch(() => {});
    refresh();
    const interval = setInterval(refresh, 30000);
    return () => clearInterval(interval);
  }, [setSavings]);

  // Global keyboard shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        setCommandPaletteOpen(!commandPaletteOpen);
      }
      if ((e.metaKey || e.ctrlKey) && e.key === 'i') {
        e.preventDefault();
        toggleSystemPanel();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [commandPaletteOpen, setCommandPaletteOpen, toggleSystemPanel]);

  return (
    <>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<ChatPage />} />
          <Route path="dashboard" element={<DashboardPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="get-started" element={<Navigate to="/" replace />} />
          <Route path="data-sources" element={<DataSourcesPage />} />
          <Route path="agents" element={<AgentsPage />} />
          <Route path="logs" element={<LogsPage />} />
        </Route>
      </Routes>
      <Toaster position="bottom-right" />
      {commandPaletteOpen && <CommandPalette />}
    </>
  );
}
