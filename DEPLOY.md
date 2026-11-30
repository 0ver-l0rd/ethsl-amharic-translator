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
7. Uploads: run `supabase/migrations/0002_uploads.sql` the same way. It adds the uploads and profiles tables, their rules and "Delete my account".
8. Run `supabase/migrations/0003_admin_roles.sql` and then `supabase/migrations/0004_training.sql`. After that, admins can make other people admins (or remove them) on the Admin page's Users tab. Only the very first admin needs the SQL `insert` from step 6. Nobody can remove their own admin role, so there is always at least one admin.

If sign-in fails with "Unable to exchange external code", the Client secret in Supabase doesn't match the Google client. In the Google client, use **Add secret**, then paste the new secret into Supabase.

In the Hugging Face Space, `HF_TOKEN` must be a **secret**, not a variable, because variables are public. Use a classic **Read** token: a fine-grained one may not see a private repository created after the token was made.

## 4. Cloudinary: contributed videos

1. Create a free account at cloudinary.com.
2. On the Dashboard (API Keys), note the **Cloud name**, **API key** and **API secret**.
3. The three go into Vercel (next step) as server-only settings. The secret never goes in the code or in a `NEXT_PUBLIC_` setting.

Videos are uploaded as private ("authenticated") files into `ethsl/uploads/<user id>/`. Only the website's server can hand out links to watch them, and only to the uploader and admins.

## 5. Vercel: the website

1. At vercel.com, import the GitHub repository and set **Root Directory** to `web`.
2. Set these environment variables:
   - `NEXT_PUBLIC_RECOGNITION_URL` = `https://<user>-ethsl-recognition.hf.space`
   - `NEXT_PUBLIC_SUPABASE_URL` = the Supabase Project URL
   - `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` = the publishable key (or `NEXT_PUBLIC_SUPABASE_ANON_KEY` = the anon key, in older projects)
   - `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, `CLOUDINARY_API_SECRET` = from Cloudinary (server-only)
   - Do **not** set `NEXT_PUBLIC_AUTH_DISABLED`.
3. Deploy, and note the address (e.g. `https://ethsl.vercel.app`).
4. Back in the Hugging Face Space, add the variable `ALLOWED_ORIGINS` = that address, so only the website can connect.

If Vercel can't link the GitHub repository (only the repository's owner can install Vercel's GitHub app), deploy from a laptop instead: `cd web && npx vercel login`, then `npx vercel deploy --prod --yes` after each change.

## 6. Training on contributed videos (team laptop)

1. Copy `.env.example` to `.env` in the repository folder (git ignores it) and fill it in:
   - the Supabase **secret** key (`sb_secret_…`, Project Settings > API Keys). It can read every upload, so it stays on this laptop.
   - the three Cloudinary values;
   - `ETHSL_SPACE` and `ETHSL_MODEL_REPO`.
2. Optional: `data/contributions/team_emails.json` maps team members' Google emails to their first names, e.g. `{"someone@example.com": "estifanos"}`, so their videos keep the signer IDs s01–s04. This file is personal data and stays local.
3. Start the training worker and leave it running: `python scripts/train_worker.py`. Then an admin can click **Train a new model** on the Admin page's Training tab. The worker:
   - brings in the approved videos;
   - keeps the repetitions the splitter didn't flag;
   - trains five models (about 30 minutes);
   - puts the new model live only if it recognises the held-out team member at least as well as the current one.

   The Training tab shows each step and whether the laptop is on. Training never runs in the cloud, because it uses data that must not be uploaded.

   The manual route still works, and is described in steps 4 to 6.
4. Admins approve videos on the website's Admin page. Then run `python scripts/sync_contributions.py`, which:
   - downloads the newly approved videos;
   - splits each into repetitions under an anonymous signer ID (c01, c02, …);
   - deletes the local copies of any video its owner has since deleted.

   `--dry-run` only shows what it would do.
5. In the local app (`python app/web`), open the Review tab, untick bad repetitions, approve, then retrain.
6. Publish the new model with `python scripts/publish_model.py --note "what changed"`. It uploads the model and its info (date, score on the held-out signer, your note) to the private repository, then restarts the server. The Admin page's Model tab shows the result.

## 7. Training on Hugging Face (no laptop needed)

The trainer Space runs on the CPU hardware that PRO includes. A training run takes a few hours there, against about 30 minutes on the laptop. Translation isn't slowed, because it is a separate Space. The Gonfa authors agreed to their data being kept in a private repository for this.

1. Push the training data once to a **private** dataset repository: `python scripts/training_data.py push --repo <user>/ethsl-training-data`.
   - It sends only the body-point files, the vocabulary, the pretrained model and the contribution records: no videos, and never `team_emails.json`.
2. Deploy the trainer: `python scripts/deploy_trainer.py`. It needs these in `.env`:
   - `ETHSL_TRAINER_SPACE`, `ETHSL_DATA_REPO`, `ETHSL_SPACE`, `ETHSL_MODEL_REPO`, `SUPABASE_URL`, `CLOUDINARY_CLOUD_NAME`.
3. In the trainer Space's Settings > Variables and secrets, add these under **Secrets** (not Variables):
   - `SUPABASE_SECRET_KEY`, `CLOUDINARY_API_KEY`, `CLOUDINARY_API_SECRET`;
   - `HF_TOKEN`: a classic **Write** token, because it writes to the data and model repositories and restarts the recognition Space;
   - optionally `TEAM_EMAILS`, as JSON, e.g. `{"someone@example.com": "estifanos"}`.
4. In Vercel, add `TRAINER_URL` = `https://<user>-ethsl-trainer.hf.space`. The website visits it to wake the trainer when an admin clicks **Train a new model**.
5. After a cloud training, run `python scripts/training_data.py pull` before training on the laptop, so the laptop has the new clips too.

## Running it on a laptop

```
ALLOW_ANONYMOUS=1 .venv/bin/uvicorn server.main:app --port 8000     # recognition server, no sign-in
cd web && cp .env.example .env.local && npm install && npm run dev   # website on http://localhost:3000
```

`.env.example` turns sign-in off for local testing (`NEXT_PUBLIC_AUTH_DISABLED=1`).

## Notes

- The free Space sleeps after about 48 hours without visitors. The first visit then waits 1–2 minutes, so open the site before a demo.
- The defense demo uses the local app (`python app/web`), which works without the internet.
