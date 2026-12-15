# Build context: app/frontend (see app/compose.yaml). Two stages: type check and build, then a small standalone runtime.
FROM node:22-alpine AS build
WORKDIR /srv/frontend
ENV NEXT_TELEMETRY_DISABLED=1
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
# Server-side rewrite target, frozen at build time. Rebuild if the API address changes.
ARG PHYSCOPE_API_URL=http://backend:8000
ENV PHYSCOPE_API_URL=$PHYSCOPE_API_URL
RUN npm run lint && npm run build

FROM node:22-alpine
RUN addgroup -S physcope && adduser -S physcope -G physcope
WORKDIR /srv/app
ENV NODE_ENV=production PORT=3000 HOSTNAME=0.0.0.0 NEXT_TELEMETRY_DISABLED=1
COPY --from=build --chown=physcope:physcope /srv/frontend/.next/standalone ./
COPY --from=build --chown=physcope:physcope /srv/frontend/.next/static ./.next/static
USER physcope
EXPOSE 3000
HEALTHCHECK --interval=15s --timeout=4s --retries=5 CMD wget -qO- http://127.0.0.1:3000/ >/dev/null || exit 1
CMD ["node", "server.js"]
