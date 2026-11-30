-- Admins can make other people admins (or remove them) from the Admin page's Users tab.
-- Run once in Supabase (SQL Editor > New query > paste > Run), after 0002_uploads.sql.
--
-- The website still can't write user_roles directly: the only way in is set_admin(), which
-- checks that the caller is an admin. Nobody can remove their own admin role, so the team
-- can never lock itself out.

alter table public.user_roles
  add column if not exists added_by uuid references auth.users (id) on delete set null;

create or replace function public.set_admin(target uuid, make_admin boolean)
returns void
language plpgsql security definer set search_path = public
as $$
begin
  if not public.is_admin() then
    raise exception 'Only admins can change who is an admin.' using errcode = '42501';
  end if;
  if not exists (select 1 from auth.users where id = target) then
    raise exception 'That person has not signed in yet.' using errcode = 'P0002';
  end if;
  if make_admin then
    insert into public.user_roles (user_id, role, added_by)
    values (target, 'admin', auth.uid())
    on conflict (user_id) do update set role = 'admin', added_by = auth.uid(), added_at = now();
  else
    if target = auth.uid() then
      raise exception 'You can''t remove your own admin role. Ask another admin.' using errcode = '42501';
    end if;
    delete from public.user_roles where user_id = target;
  end if;
end;
$$;

revoke all on function public.set_admin(uuid, boolean) from public, anon;
grant execute on function public.set_admin(uuid, boolean) to authenticated;
