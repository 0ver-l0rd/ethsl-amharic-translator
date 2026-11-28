import type { Config } from "tailwindcss";

// The same palette as the defense slides: deep navy ink, warm paper, a teal accent and a gold highlight.
export default {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        ink: { DEFAULT: "#14233A", soft: "#4A5566", quiet: "#6B7584" },
        paper: { DEFAULT: "#F6F3EC", deep: "#ECE6D9", card: "#FBFAF6", line: "#DCD5C6" },
        brand: { DEFAULT: "#23706E", dark: "#1A5654", tint: "#E6F0EE" },
        gold: { DEFAULT: "#E3A72F", tint: "#FBF0D9" },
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
