import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Self-contained server bundle for the Docker image (node server.js, no node_modules needed).
  output: "standalone",
  // The microphone needs a secure context; Vercel serves HTTPS. Locally, http://localhost is allowed.
  async headers() {
    return [{ source: "/(.*)", headers: [{ key: "Permissions-Policy", value: "microphone=(self)" }] }];
  },
};

export default nextConfig;
