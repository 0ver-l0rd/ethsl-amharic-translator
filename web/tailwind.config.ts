import type { Config } from "tailwindcss";

// The palette of the defense slides (navy ink, warm paper, teal, gold), as CSS variables in
// globals.css so every page switches between the light and dark themes by itself.
const v = (name: string) => `rgb(var(--${name}) / <alpha-value>)`;

export default {
  darkMode: "class",
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        ink: { DEFAULT: v("ink"), soft: v("ink-soft"), quiet: v("ink-quiet") },
        paper: { DEFAULT: v("paper"), deep: v("paper-deep"), card: v("paper-card"), line: v("paper-line") },
        brand: { DEFAULT: v("brand"), dark: v("brand-dark"), tint: v("brand-tint") },
        gold: { DEFAULT: "#E3A72F", tint: v("gold-tint") },
        onbrand: v("onbrand"),
        danger: { DEFAULT: v("danger"), tint: v("danger-tint"), line: v("danger-line") },
        // The same in both themes: camera and video surfaces, and text on them
        night: "#14233A",
        snow: "#F6F3EC",
      },
      fontFamily: {
        sans: ["var(--font-inter)", "var(--font-ethiopic)", "system-ui", "sans-serif"],
        display: ["var(--font-grotesk)", "var(--font-ethiopic)", "system-ui", "sans-serif"],
        ethiopic: ["var(--font-ethiopic)", "var(--font-inter)", "sans-serif"],
      },
    },
  },
  plugins: [],
} satisfies Config;
