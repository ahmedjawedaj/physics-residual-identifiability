import type { NextConfig } from "next";
const nextConfig: NextConfig = {
  reactStrictMode: true,
  output: "standalone", // small production image: node server.js, no full node_modules
  async rewrites() {
    return [{ source: "/api/:path*", destination: (process.env.PHYSCOPE_API_URL || "http://127.0.0.1:8012") + "/api/:path*" }];
  },
};
export default nextConfig;
