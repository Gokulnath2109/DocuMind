import { useState } from 'react';

export function AuthPage({
  loading,
  error,
  message,
  onLogin,
  onRegister,
  onClearFeedback,
}) {
  const [mode, setMode] = useState('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [localError, setLocalError] = useState(null);

  const switchMode = (nextMode) => {
    setMode(nextMode);
    setLocalError(null);
    onClearFeedback();
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setLocalError(null);

    if (mode === 'register') {
      if (name.trim().length < 2) {
        setLocalError('Name must be at least 2 characters.');
        return;
      }
      if (password.length < 8 || !/[A-Za-z]/.test(password) || !/\d/.test(password)) {
        setLocalError(
          'Password must be at least 8 characters and include a letter and a digit.'
        );
        return;
      }
      if (password !== confirmPassword) {
        setLocalError('Passwords do not match.');
        return;
      }
      const ok = await onRegister({ name: name.trim(), email: email.trim(), password });
      if (ok) {
        setMode('login');
        setPassword('');
        setConfirmPassword('');
      }
      return;
    }

    await onLogin({ email: email.trim(), password });
  };

  const displayError = localError || error;

  return (
    <div className="auth-card">
      <div className="auth-tabs">
        <button
          type="button"
          className={`tab-nav__btn ${mode === 'login' ? 'is-active' : ''}`}
          onClick={() => switchMode('login')}
        >
          Sign In
        </button>
        <button
          type="button"
          className={`tab-nav__btn ${mode === 'register' ? 'is-active' : ''}`}
          onClick={() => switchMode('register')}
        >
          Create Account
        </button>
      </div>

      <h2 className="auth-card__title">
        {mode === 'login' ? 'Sign in to DocuMind' : 'Create your DocuMind account'}
      </h2>
      <p className="auth-card__subtitle">
        {mode === 'login'
          ? 'Access your private documents and grounded RAG conversations.'
          : 'Your documents and chat history are isolated to your account.'}
      </p>

      {displayError && <div className="chat-error">{displayError}</div>}
      {message && <div className="auth-success">{message}</div>}

      <form className="auth-form" onSubmit={handleSubmit}>
        {mode === 'register' && (
          <label className="auth-field">
            <span>Full Name</span>
            <input
              type="text"
              className="chat-input"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Alice Johnson"
              required
            />
          </label>
        )}

        <label className="auth-field">
          <span>Email Address</span>
          <input
            type="email"
            className="chat-input"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="alice@example.com"
            required
          />
        </label>

        <label className="auth-field">
          <span>Password</span>
          <input
            type="password"
            className="chat-input"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="At least 8 characters"
            required
          />
        </label>

        {mode === 'register' && (
          <label className="auth-field">
            <span>Confirm Password</span>
            <input
              type="password"
              className="chat-input"
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              placeholder="Re-enter your password"
              required
            />
          </label>
        )}

        <button type="submit" className="btn btn--primary" disabled={loading}>
          {loading
            ? 'Please wait...'
            : mode === 'login'
              ? 'Sign In'
              : 'Create Account'}
        </button>
      </form>
    </div>
  );
}
