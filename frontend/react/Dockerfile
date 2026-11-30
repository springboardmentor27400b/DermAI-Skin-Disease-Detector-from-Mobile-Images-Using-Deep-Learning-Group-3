FROM node:22-alpine AS build
WORKDIR /src/frontend/react
COPY frontend/react/package.json frontend/react/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/react/ ./
RUN npm run build -- --base=/

FROM nginx:alpine
ENV PORT=80 \
    NGINX_ENVSUBST_FILTER=^(API_UPSTREAM|PORT)$
COPY frontend/react/nginx/default.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /src/frontend/react/dist/ /usr/share/nginx/html/
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD wget -q --spider "http://127.0.0.1:$PORT/" || exit 1

