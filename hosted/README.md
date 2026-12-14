# Hosted Blick

A separate Vercel Python project for Streamable HTTP. The public sample is bundled. Other videos require an operator-issued bearer token. The deployment has no OAuth flow or public account creation. It runs independently of the Astro site.

## Deploy

From a checkout on Windows with PowerShell, Python 3.12 and the Vercel CLI, run the following in this directory.

```powershell
./prepare.ps1
vercel link --project blick-mcp
vercel env add BLICK_API_KEY production --sensitive
vercel deploy --prod --yes
```

Use an independent high-entropy secret from your password manager. Do not enter it into chat, pass it as a URL parameter or commit it. If the key is missing, the bundled example remains available and all other inputs fail closed. Regenerate assets before every deployment. The prepare script verifies the ONNX SHA-256 and copies the payment clip from the website. Do not deploy the parent repository as the API root.

## Verify

GET /health checks for packaged assets. Use an MCP client for /mcp. In an environment with the project dependencies run `python smoke.py`. The default target is the production custom domain. Anonymous tests exercise discovery, inference, an invalid bearer, and access control. Supplying BLICK_API_KEY via the process environment also tests an HTTPS download and a simulated client file handoff using only the public sample. This never reads the user's screen.

## Operations

This adapter deliberately returns a single sheet. It uses the SDK downloader with temporary cleanup, checks public destinations, limits input to 50 MiB with a 30-second download budget, and accepts short H.264 MP4 recordings up to 1080p. The input URL must start with HTTPS. Use direct URLs without redirects. No shared frame history is kept. A warm instance serializes inference and throttles requests in memory. This is not a distributed quota. Configure provider-side usage alerts and gateway enforcement before widening access. A shared owner credential is intended only for trusted clients. Rotate it by replacing the production variable and deploying again. The static site must never receive this key.

For this Windows checkout, the original operator credential is protected by Windows DPAPI in the ignored .vercel directory. Load it into the current process for the smoke test without printing it.

```powershell
$protected = Get-Content -LiteralPath .vercel/owner-key.dpapi | ConvertTo-SecureString
$env:BLICK_API_KEY = [Net.NetworkCredential]::new('', $protected).Password
try { python smoke.py } finally { Remove-Item Env:BLICK_API_KEY }
```
