# Security Policy

## Reporting a Vulnerability

If you discover a security issue in this repository, do not open a public issue with sensitive details.
Report it privately via GitHub Security Advisories on this repository.

## Safe Usage & Secret Handling

- Never commit `.env`, `.pw_profile/`, or runtime logs under `logs/`.
- Keep `OPENROUTER_API_KEY` in local environment variables or an untracked `.env` file.
- Run manual logins yourself (`--login-wait`); do not pass account passwords in CLI prompts.
- High-risk browser actions (`apply`, `send`, `pay`, `delete`, `confirm`) require explicit human confirmation via `SafetyEngine`.
