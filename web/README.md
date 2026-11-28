# EthSL Translator website

The hosted site's front end: Next.js, Tailwind CSS, Supabase sign-in with Google, and MediaPipe Holistic running in
the visitor's browser. It sends only body-point numbers to the recognition server (`../server`).

```
cp .env.example .env.local   # local testing: sign-in off, server at http://localhost:8000
npm install
npm run dev                  # http://localhost:3000
```

How to put it online: see `../DEPLOY.md`.
