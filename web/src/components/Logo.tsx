/** The EthSL Translator mark: a signing hand, and the sound waves of the speech it becomes. */
export function Logo({ size = 36, className = "" }: { size?: number; className?: string }) {
  return (
    <svg viewBox="0 0 64 64" width={size} height={size} className={className} aria-hidden="true">
      <rect width="64" height="64" rx="15" fill="#14233A" />
      <g fill="#E3A72F" transform="translate(-6 1)">
        <rect x="23" y="15" width="6.4" height="24" rx="3.2" />
        <rect x="31" y="11" width="6.4" height="27" rx="3.2" />
        <rect x="39" y="13.5" width="6.4" height="25" rx="3.2" />
        <rect x="47" y="19.5" width="6" height="20" rx="3" />
        <rect x="23" y="30" width="30" height="22" rx="10" />
        <rect x="22.5" y="29" width="7.4" height="19" rx="3.7" transform="rotate(-38 26.2 47)" />
      </g>
      <g fill="none" stroke="#7FC8C3" strokeWidth="2.6" strokeLinecap="round">
        <path d="M51 27 A9 9 0 0 1 51 39" />
        <path d="M55.5 23 A15 15 0 0 1 55.5 43" />
      </g>
    </svg>
  );
}
