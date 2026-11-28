-- Who is an admin on the hosted site. Everyone else who signs in is an ordinary user.
-- Run once in Supabase: SQL Editor > New query > paste > Run.
-- To make someone an admin afterwards (they must have signed in once), run, with their email:
--   insert into public.user_roles (user_id, role)
--   select id, 'admin' from auth.users where email = '<their email>'
--   on conflict (user_id) do update set role = excluded.role;

create table if not exists public.user_roles (
  user_id  uuid primary key references auth.users (id) on delete cascade,
  role     text not null check (role in ('admin')),
  added_at timestamptz not null default now()
);

alter table public.user_roles enable row level security;

-- A signed-in person can read only their own role. Nobody can add or change roles from the
-- website: there is no insert, update or delete policy, so only the SQL Editor can.
drop policy if exists "read own role" on public.user_roles;
create policy "read own role" on public.user_roles
  for select to authenticated using (user_id = auth.uid());

revoke all on public.user_roles from anon;
revoke insert, update, delete on public.user_roles from authenticated;
grant select on public.user_roles to authenticated;
