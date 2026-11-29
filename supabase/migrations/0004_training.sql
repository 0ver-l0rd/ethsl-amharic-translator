-- "Train a new model" from the Admin page. Run once in Supabase (SQL Editor), after 0003.
--
-- An admin queues a run; scripts/train_worker.py on the team laptop (with the secret key,
-- which bypasses these rules) picks it up, reports its progress here and finishes it.
-- Training itself never leaves the laptop: it needs data that must not be uploaded.

create table if not exists public.training_runs (
  id            uuid primary key default gen_random_uuid(),
  requested_by  uuid default auth.uid() references auth.users (id) on delete set null,
  requested_at  timestamptz not null default now(),
  status        text not null default 'queued'
                check (status in ('queued', 'running', 'published', 'kept_old', 'nothing_new', 'failed', 'cancelled')),
  step          text,
  started_at    timestamptz,
  finished_at   timestamptz,
  videos_added  int,
  clips_added   int,
  test_signer   text,
  old_accuracy  real,
  new_accuracy  real,
  message       text
);
create index if not exists training_runs_time_idx on public.training_runs (requested_at desc);
-- At most one run waiting or running at a time
create unique index if not exists one_active_training on public.training_runs ((true))
  where status in ('queued', 'running');

alter table public.training_runs enable row level security;

drop policy if exists "admins read training runs" on public.training_runs;
create policy "admins read training runs" on public.training_runs
  for select to authenticated using (public.is_admin());

drop policy if exists "admins queue training" on public.training_runs;
create policy "admins queue training" on public.training_runs
  for insert to authenticated with check (
    public.is_admin() and requested_by = auth.uid() and status = 'queued'
    and started_at is null and finished_at is null
  );

-- Admins may only cancel a run that hasn't started
drop policy if exists "admins cancel queued training" on public.training_runs;
create policy "admins cancel queued training" on public.training_runs
  for update to authenticated using (public.is_admin() and status = 'queued')
  with check (public.is_admin() and status = 'cancelled');

revoke all on public.training_runs from anon;
grant select, insert, update on public.training_runs to authenticated;

-- When the team laptop's worker last checked in, so the Admin page can say if it is on
create table if not exists public.training_worker (
  id        int primary key default 1 check (id = 1),
  last_seen timestamptz
);
alter table public.training_worker enable row level security;
drop policy if exists "admins read worker" on public.training_worker;
create policy "admins read worker" on public.training_worker
  for select to authenticated using (public.is_admin());
revoke all on public.training_worker from anon;
grant select on public.training_worker to authenticated;
