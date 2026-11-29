# ==============================================================================
# DermAI Frontend - Multi-Stage Container Image Definition
# Stage 1: Build Vite React Production Bundle
# Stage 2: Serve via Lightweight Nginx Alpine Reverse Proxy
# ==============================================================================

# Stage 1: Build Vite Production Assets
FROM node:20-alpine AS builder

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

# Stage 2: Production Web Server
FROM nginx:alpine

# Copy built frontend distribution
COPY --from=builder /app/dist /usr/share/nginx/html

# Copy customized Nginx reverse proxy configuration
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD wget -q --spider http://localhost/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
