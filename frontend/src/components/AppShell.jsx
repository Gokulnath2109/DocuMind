import { useState } from 'react';

function NavIcon({ id }) {
  const props = {
    className: 'sidebar__icon',
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.8,
    strokeLinecap: 'round',
    strokeLinejoin: 'round',
    'aria-hidden': 'true',
  };
  if (id === 'dashboard') {
    return (
      <svg {...props}>
        <rect x="3" y="3" width="7" height="7" rx="1.5" />
        <rect x="14" y="3" width="7" height="7" rx="1.5" />
        <rect x="3" y="14" width="7" height="7" rx="1.5" />
        <rect x="14" y="14" width="7" height="7" rx="1.5" />
      </svg>
    );
  }
  if (id === 'documents') {
    return (
      <svg {...props}>
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
        <polyline points="14 2 14 8 20 8" />
        <line x1="8" y1="13" x2="16" y2="13" />
        <line x1="8" y1="17" x2="13" y2="17" />
      </svg>
    );
  }
  if (id === 'chat') {
    return (
      <svg {...props}>
        <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
      </svg>
    );
  }
  if (id === 'evaluation') {
    return (
      <svg {...props}>
        <line x1="18" y1="20" x2="18" y2="10" />
        <line x1="12" y1="20" x2="12" y2="4" />
        <line x1="6" y1="20" x2="6" y2="14" />
      </svg>
    );
  }
  return (
    <svg {...props}>
      <circle cx="12" cy="12" r="3" />
      <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
    </svg>
  );
}

const NAV_GROUPS = [
  {
    label: 'Workspace',
    items: [
      { id: 'dashboard', label: 'Dashboard' },
      { id: 'documents', label: 'Documents', badgeKey: 'documents' },
      { id: 'chat', label: 'AI Chat', badgeKey: 'conversations' },
    ],
  },
  {
    label: 'Quality & System',
    items: [
      { id: 'evaluation', label: 'Evaluation' },
      { id: 'settings', label: 'Settings' },
    ],
  },
];

function getInitials(name) {
  if (!name) return 'U';
  const parts = name.trim().split(/\s+/);
  return parts
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() || '')
    .join('');
}

export function AppShell({
  user,
  activeTab,
  onSelectTab,
  pageTitle,
  pageDescription,
  headerActions,
  backendStatus,
  counts = {},
  onLogout,
  children,
}) {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const handleNav = (tabId) => {
    onSelectTab(tabId);
    setSidebarOpen(false);
  };

  const statusLabel =
    backendStatus === 'connected'
      ? 'System Online'
      : backendStatus === 'checking'
        ? 'Checking...'
        : 'Disconnected';

  const statusClass =
    backendStatus === 'connected'
      ? 'status-badge--connected'
      : backendStatus === 'checking'
        ? 'status-badge--checking'
        : 'status-badge--disconnected';

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${sidebarOpen ? 'is-open' : ''}`}
        onClick={() => setSidebarOpen(false)}
        aria-hidden="true"
      />

      <aside className={`sidebar ${sidebarOpen ? 'is-open' : ''}`} aria-label="Primary Navigation">
        <div className="sidebar__top">
          <div className="sidebar__brand">
            <div className="sidebar__brand-left">
              <div className="sidebar__logo" aria-hidden="true">
                D
              </div>
              <div>
                <h1 className="sidebar__title">DocuMind</h1>
                <p className="sidebar__tagline">Document Intelligence</p>
              </div>
            </div>
            <button
              type="button"
              className="btn btn--ghost btn--xs sidebar__close"
              onClick={() => setSidebarOpen(false)}
              aria-label="Close navigation"
            >
              Close
            </button>
          </div>

          <nav className="sidebar__nav">
            {NAV_GROUPS.map((group) => (
              <div key={group.label} className="sidebar__group">
                <span className="sidebar__group-label">{group.label}</span>
                {group.items.map((item) => {
                  const isActive = activeTab === item.id;
                  const badge = item.badgeKey ? counts[item.badgeKey] : null;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`sidebar__link ${isActive ? 'is-active' : ''}`}
                      onClick={() => handleNav(item.id)}
                      aria-current={isActive ? 'page' : undefined}
                    >
                      <span className="sidebar__link-left">
                        <NavIcon id={item.id} />
                        <span>{item.label}</span>
                      </span>
                      {typeof badge === 'number' && (
                        <span className="sidebar__badge">{badge}</span>
                      )}
                    </button>
                  );
                })}
              </div>
            ))}
          </nav>
        </div>

        <div className="sidebar__footer">
          <div className="sidebar__user">
            <div className="sidebar__avatar" aria-hidden="true">
              {getInitials(user?.name)}
            </div>
            <div className="sidebar__user-meta">
              <span className="sidebar__user-name" title={user?.name}>
                {user?.name || 'User'}
              </span>
              <span className="sidebar__user-email" title={user?.email}>
                {user?.email || ''}
              </span>
            </div>
          </div>

          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={onLogout}
          >
            Sign Out
          </button>
        </div>
      </aside>

      <div className="app-main">
        <header className="app-header">
          <div className="app-header__left">
            <button
              type="button"
              className="btn btn--secondary btn--sm app-header__menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              Menu
            </button>
            <div>
              <h2 className="app-header__title">{pageTitle}</h2>
              {pageDescription && (
                <p className="app-header__subtitle">{pageDescription}</p>
              )}
            </div>
          </div>

          <div className="app-header__right">
            <span className={`status-badge ${statusClass}`}>
              <span className="status-badge__dot" />
              {statusLabel}
            </span>
            {headerActions}
          </div>
        </header>

        <main className="app-content">{children}</main>
      </div>
    </div>
  );
}
