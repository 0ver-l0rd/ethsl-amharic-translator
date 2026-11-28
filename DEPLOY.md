# Putting the translator online

The hosted site has two parts:

- **Recognition server** (`server/`): Python on a Hugging Face Docker Space. It receives body-point numbers over a WebSocket and sends back words and speech.
- **Website** (`web/`): Next.js on Vercel. Visitors sign in with Google through Supabase, and their browser runs MediaPipe itself.

No video leaves a visitor's device while translating. The model stays in a private Hugging Face repository.

Keys go only into each service's settings, never into the code or this public repository.

## 1. Hugging Face: the recognition server

1. Create an account at huggingface.co and make a token with **write** access (Settings > Access Tokens). Docker Spaces need a **PRO** subscription (huggingface.co/pro); a free account can create the private model repository but not the Space.
2. On this Mac: `.venv/bin/huggingface-cli login` and paste the token.
3. Run:
   ```
   .venv/bin/python scripts/deploy_server.py --space <user>/ethsl-recognition --model-repo <user>/ethsl-model
   ```
   This uploads `best_model.h5` to a **private** model repository (the script refuses a public one) and the server code to a Docker Space.
4. Make a second token with **read** access. In the Space: Settings > Variables and secrets > New secret, name `HF_TOKEN`, value: the read token.
5. Wait for the Space to build (a few minutes). Then `https://<user>-ethsl-recognition.hf.space/health` should show `"model_loaded": true`.

After retraining, publish the new model with:
```
.venv/bin/python scripts/deploy_server.py --space <user>/ethsl-recognition --model-repo <user>/ethsl-model --model-only
```

## 2. Google Cloud: the "Sign in with Google" client

1. Go to console.cloud.google.com and create a project (e.g. "EthSL Translator").
2. Go to APIs & Services > OAuth consent screen and choose **External**. Fill in the app name, support email and developer email. The default scopes (email, profile, openid) are enough.
3. Go to APIs & Services > Credentials > Create credentials > **OAuth client ID** and choose **Web application**.
   - Authorised redirect URI: `https://<your-supabase-project>.supabase.co/auth/v1/callback`. You get this URL in step 3 below; you can come back and add it.
4. Keep the **Client ID** and **Client secret** for Supabase.

## 3. Supabase: sign-in

1. Create a project at supabase.com (free plan).
2. Go to Authentication > Providers > **Google**. Turn it on and paste the Client ID and Client secret.
3. Go to Authentication > URL Configuration:
   - **Site URL:** the Vercel address from step 4 (e.g. `https://ethsl.vercel.app`).
   - **Redirect URLs:** add `https://ethsl.vercel.app/auth/callback` and, for local testing, `http://localhost:3000/auth/callback`.
4. Go to Project Settings > API Keys and copy the **Project URL** and the **publishable** key (`sb_publishable_…`) for Vercel. Older projects show an **anon public** key instead.
5. In the Hugging Face Space, add the variable `SUPABASE_URL` = the Project URL. The server uses it to check sign-in tokens.
6. Admin accounts: in SQL Editor > New query, run `supabase/migrations/0001_roles.sql`. Then, for each team member who has signed in once, run the `insert` shown at the top of that file with their email. Admins see an **Admin** badge. Nobody can make themselves an admin from the website.

If sign-in fails with "Unable to exchange external code", the Client secret in Supabase doesn't match the Google client. In the Google client, use **Add secret**, then paste the new secret into Supabase.

In the Hugging Face Space, `HF_TOKEN` must be a **secret**, not a variable, because variables are public. Use a classic **Read** token: a fine-grained one may not see a private repository created after the token was made.

## 4. Vercel: the website

1. At vercel.com, import the GitHub repository and set **Root Directory** to `web`.
2. Set these environment variables:
   - `NEXT_PUBLIC_RECOGNITION_URL` = `https://<user>-ethsl-recognition.hf.space`
   - `NEXT_PUBLIC_SUPABASE_URL` = the Supabase Project URL
   - `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` = the publishable key (or `NEXT_PUBLIC_SUPABASE_ANON_KEY` = the anon key, in older projects)
   - Do **not** set `NEXT_PUBLIC_AUTH_DISABLED`.
3. Deploy, and note the address (e.g. `https://ethsl.vercel.app`).
4. Back in the Hugging Face Space, add the variable `ALLOWED_ORIGINS` = that address, so only the website can connect.

## Running it on a laptop

```
ALLOW_ANONYMOUS=1 .venv/bin/uvicorn server.main:app --port 8000     # recognition server, no sign-in
cd web && cp .env.example .env.local && npm install && npm run dev   # website on http://localhost:3000
```

`.env.example` turns sign-in off for local testing (`NEXT_PUBLIC_AUTH_DISABLED=1`).

## Notes

- The free Space sleeps after about 48 hours without visitors. The first visit then waits 1–2 minutes, so open the site before a demo.
- The defense demo uses the local app (`python app/web`), which works without the internet.
