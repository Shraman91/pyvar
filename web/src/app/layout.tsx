import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono, Space_Grotesk } from "next/font/google";
import "./globals.css";

const displayFont = Space_Grotesk({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-display",
  display: "swap",
});

const sansFont = Inter({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-sans",
  display: "swap",
});

const monoFont = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "PYVAR — Precision Football VAR Studio",
  description:
    "Semi-automated single-camera football VAR assistant featuring SoccerNet 29-keypoint pitch calibration, pose-based FIFA Law 11 offside evaluation, and broadcast telemetry exports.",
};

export const viewport: Viewport = {
  colorScheme: "dark light",
  themeColor: "#070708",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${displayFont.variable} ${sansFont.variable} ${monoFont.variable}`}
      suppressHydrationWarning
    >
      <body className="font-sans antialiased overflow-x-clip">
        <a
          href="#workspace"
          className="visually-hidden fixed top-3 left-3 z-50 rounded bg-[var(--accent-solid)] px-3 py-2 text-sm font-semibold text-[var(--accent-ink)]"
        >
          Skip to VAR workspace
        </a>
        {children}
      </body>
    </html>
  );
}
