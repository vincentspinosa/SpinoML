export const metadata = { title: "SpinoML in Next.js" };

export default function Layout({ children }) {
  return (
    <html lang="en">
      <body style={{ font: "16px system-ui", margin: 24 }}>{children}</body>
    </html>
  );
}
