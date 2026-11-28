"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import type { Session } from "@supabase/supabase-js";
import { AUTH_DISABLED } from "@/lib/config";
import { supabase } from "@/lib/supabase";

type User = { id: string; name: string; email: string | null; avatar: string | null };

type Auth = {
  user: User | null;
  token: string | null;
  loading: boolean;
  signIn: (next?: string) => Promise<void>;
  signOut: () => Promise<void>;
};

const AuthContext = createContext<Auth | null>(null);

const DEV_USER: User = { id: "dev", name: "Developer", email: null, avatar: null };

function toUser(s: Session | null): User | null {
  if (!s) return null;
  const m = s.user.user_metadata || {};
  return {
    id: s.user.id,
    name: m.full_name || m.name || s.user.email || "Signed in",
    email: s.user.email ?? null,
    avatar: m.avatar_url || m.picture || null,
  };
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [loading, setLoading] = useState(!AUTH_DISABLED);

  useEffect(() => {
    const sb = supabase();
    if (!sb) return;
    sb.auth.getSession().then(({ data }) => {
      setSession(data.session);
      setLoading(false);
    });
    const { data } = sb.auth.onAuthStateChange((_event, s) => setSession(s));
    return () => data.subscription.unsubscribe();
  }, []);

  const value: Auth = {
    user: AUTH_DISABLED ? DEV_USER : toUser(session),
    token: AUTH_DISABLED ? null : session?.access_token ?? null,
    loading,
    signIn: async (next = "/translate") => {
      const sb = supabase();
      if (!sb) {
        window.location.href = next;
        return;
      }
      await sb.auth.signInWithOAuth({
        provider: "google",
        options: { redirectTo: `${window.location.origin}/auth/callback?next=${encodeURIComponent(next)}` },
      });
    },
    signOut: async () => {
      await supabase()?.auth.signOut();
      window.location.href = "/";
    },
  };
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): Auth {
  const a = useContext(AuthContext);
  if (!a) throw new Error("useAuth outside AuthProvider");
  return a;
}
