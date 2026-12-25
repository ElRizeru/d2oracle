# Security Policy

## Reporting a vulnerability

If you find a security issue, leaked secret, or data-privacy bug (for example player-identifying fields entering the public Parquet dataset), do not open a public issue with details. Use GitHub's private vulnerability reporting via the **Security** tab (**Report a vulnerability**).

If private vulnerability reporting is not enabled or visible on the repository, open a minimal issue requesting a private contact channel without posting any secrets, tokens, or exploit reproducers.

Do not include real API keys, tokens, or `.env` files in reports or issues.

## Supported version

Only the latest `main` branch and the current deployed site are supported.

## Secrets and public data boundaries

- API credentials (`STRATZ_TOKEN`, `STEAM_API_KEY`, `OPENDOTA_API_KEY`, `HF_TOKEN`) belong only in local `.env` or deployment environment variables.
- The public Hugging Face dataset (`rizeru/d2oracle-data`) must never contain `steam_account_id`, Steam nicknames, or other player-identifying fields.
