import type { Metadata } from "next";
import "katex/dist/katex.min.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "DeepSearch-Local | Research Workbench",
  description: "Local-first autonomous deep research workbench powered by LangGraph & Qdrant",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="h-screen w-screen overflow-hidden bg-rail text-ink-primary antialiased">
        {children}
      </body>
    </html>
  );
}
