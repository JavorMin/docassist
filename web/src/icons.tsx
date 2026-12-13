// Icons drawn for docassist. Each one is a single line path in a 24x24 box.
const PATHS = {
  ask: "M4 4h16v12h-8l-5 4v-4H4z M10 8.3a2 2 0 1 1 2.7 1.9c-.5.2-.7.5-.7 1 M12 13.3v.1",
  cabinet: "M4 3h16v18H4z M4 9h16 M4 15h16 M10.5 6h3 M10.5 12h3 M10.5 18h3",
  newchat: "M4 4h16v12h-8l-5 4v-4H4z M12 7v6 M9 10h6",
  next: "M9 5l7 7-7 7",
  page: "M6 3h8l4 4v14H6z M14 3v4h4 M9 12h6 M9 16h6",
  prev: "M15 5l-7 7 7 7",
  retry: "M20 12a8 8 0 1 1-2.5-5.8 M18 2.5v4h-4",
  search: "M4 10.5a6.5 6.5 0 1 0 13 0a6.5 6.5 0 1 0 -13 0 M15.3 15.3L21 21",
  send: "M3.5 11.5L20.5 4l-5.5 16-4-6.5z M11 13.5L20.5 4",
  stop: "M6 6h12v12H6z",
  trash: "M4 7h16 M9 7V4h6v3 M6 7l1 14h10l1-14 M10 11v6 M14 11v6",
  upload: "M12 15V4 M8 8l4-4 4 4 M4 15v5h16v-5",
} as const;

export type IconName = keyof typeof PATHS;
export const LOGO = new URL("./logo.svg", import.meta.url).href;

export function Icon({ name, className = "size-4" }: { name: IconName; className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={`inline-block shrink-0 ${className}`} fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={PATHS[name]} />
    </svg>
  );
}
