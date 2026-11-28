-- Phase 3: contributed videos, user profiles and account deletion.
-- Run once in Supabase (SQL Editor > New query > paste > Run), after 0001_roles.sql.
--
-- The videos themselves are in Cloudinary (private); this table only records them.
-- Rules (row level security):
--   * a user sees, adds and deletes only their own uploads; admins see all and set the status
--   * an upload's Cloudinary id must sit in that user's own folder, so nobody can claim another's video
--   * profiles: a user sees their own; admins see everyone's

-- Is the signed-in person an admin? (security definer: it may read user_roles for them)
create or replace function public.is_admin()
returns boolean
language sql stable security definer set search_path = public
as $$
  select exists (select 1 from public.user_roles where user_id = auth.uid() and role = 'admin');
$$;

-- Admins can see who else is an admin (still nobody can change roles from the website)
drop policy if exists "admins read all roles" on public.user_roles;
create policy "admins read all roles" on public.user_roles
  for select to authenticated using (public.is_admin());

-- ── Profiles: name, email and photo from Google, kept for the admin user list ──────────────

create table if not exists public.profiles (
  id         uuid primary key references auth.users (id) on delete cascade,
  name       text,
  email      text,
  avatar_url text,
  created_at timestamptz not null default now()
);

create or replace function public.handle_new_user()
returns trigger
language plpgsql security definer set search_path = public
as $$
begin
  insert into public.profiles (id, name, email, avatar_url)
  values (new.id,
          coalesce(new.raw_user_meta_data ->> 'full_name', new.raw_user_meta_data ->> 'name'),
          new.email,
          coalesce(new.raw_user_meta_data ->> 'avatar_url', new.raw_user_meta_data ->> 'picture'))
  on conflict (id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user();

-- People who signed in before this ran
insert into public.profiles (id, name, email, avatar_url)
select id,
       coalesce(raw_user_meta_data ->> 'full_name', raw_user_meta_data ->> 'name'),
       email,
       coalesce(raw_user_meta_data ->> 'avatar_url', raw_user_meta_data ->> 'picture')
from auth.users
on conflict (id) do nothing;

alter table public.profiles enable row level security;
drop policy if exists "read own profile or admin" on public.profiles;
create policy "read own profile or admin" on public.profiles
  for select to authenticated using (id = auth.uid() or public.is_admin());
revoke all on public.profiles from anon;
revoke insert, update, delete on public.profiles from authenticated;
grant select on public.profiles to authenticated;

-- ── Uploads ──────────────────────────────────────────────────────────────────────────────

create table if not exists public.uploads (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null default auth.uid() references auth.users (id) on delete cascade,
  label       text not null check (label ~ '^[a-z][a-z0-9_]{0,39}$'),
  amharic     text not null check (char_length(amharic) between 1 and 60),
  english     text check (char_length(english) <= 80),
  new_word    boolean not null default false,
  public_id   text not null unique,
  duration_s  real,
  bytes       bigint,
  consent     boolean not null check (consent),
  status      text not null default 'pending' check (status in ('pending', 'approved', 'rejected')),
  review_note text check (char_length(review_note) <= 300),
  reviewed_by uuid references auth.users (id) on delete set null,
  reviewed_at timestamptz,
  synced_at   timestamptz,
  created_at  timestamptz not null default now()
);
create index if not exists uploads_user_idx on public.uploads (user_id, created_at desc);
create index if not exists uploads_status_idx on public.uploads (status, created_at desc);

alter table public.uploads enable row level security;

drop policy if exists "read own uploads or admin" on public.uploads;
create policy "read own uploads or admin" on public.uploads
  for select to authenticated using (user_id = auth.uid() or public.is_admin());

drop policy if exists "add own pending upload" on public.uploads;
create policy "add own pending upload" on public.uploads
  for insert to authenticated with check (
    user_id = auth.uid()
    and status = 'pending'
    and reviewed_by is null and reviewed_at is null and synced_at is null
    and public_id like 'ethsl/uploads/' || auth.uid()::text || '/%'
  );

drop policy if exists "delete own uploads or admin" on public.uploads;
create policy "delete own uploads or admin" on public.uploads
  for delete to authenticated using (user_id = auth.uid() or public.is_admin());

drop policy if exists "admins review uploads" on public.uploads;
create policy "admins review uploads" on public.uploads
  for update to authenticated using (public.is_admin()) with check (public.is_admin());

revoke all on public.uploads from anon;
grant select, insert, delete, update on public.uploads to authenticated;

-- ── "Delete my account": removes the sign-in, profile, role and upload records ────────────
-- (the website deletes the videos from Cloudinary first)
create or replace function public.delete_my_account()
returns void
language plpgsql security definer set search_path = public
as $$
begin
  if auth.uid() is null then
    raise exception 'not signed in';
  end if;
  delete from auth.users where id = auth.uid();
end;
$$;
revoke all on function public.delete_my_account() from public, anon;
grant execute on function public.delete_my_account() to authenticated;
