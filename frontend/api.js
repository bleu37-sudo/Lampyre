class ApiError extends Error {
      constructor(message, status = 0, payload = null) {
        super(message);
        this.name = "ApiError";
        this.status = status;
        this.payload = payload;
      }
    }

    function extractApiError(payload, response) {
      if (payload && typeof payload === "object") {
        return payload.detail || payload.error || payload.message || `Erreur HTTP ${response.status}`;
      }
      return String(payload || `Erreur HTTP ${response.status}`);
    }

    async function parseApiResponse(response) {
      const contentType = response.headers.get("content-type") || "";
      if (contentType.startsWith("image/") || contentType === "application/octet-stream") {
        return response.blob();
      }
      if (contentType.includes("application/json")) {
        return response.json();
      }
      const text = await response.text();
      return text;
    }

    async function api(path, options = {}) {
      const headers = new Headers(options.headers || {});
      if (sessionToken) {
        headers.set(sessionTokenHeader, sessionToken);
      }
      let body = options.body;
      if (body && typeof body === "object" && !(body instanceof FormData) && !(body instanceof Blob)) {
        headers.set("Content-Type", "application/json");
        body = JSON.stringify(body);
      }
      const response = await fetch(path, { ...options, headers, body });
      let payload = null;
      try {
        payload = await parseApiResponse(response);
      } catch (parseError) {
        if (response.ok) throw new ApiError(tr("Unreadable server response.", "Réponse serveur illisible."), response.status);
      }
      if (!response.ok || (payload && typeof payload === "object" && payload.ok === false)) {
        throw new ApiError(extractApiError(payload, response), response.status, payload);
      }
      return payload;
    }

    function configureSessionFromStatus(data) {
      const token = data.session_token || data.csrf_token || data.auth_token || "";
      if (token) {
        sessionToken = String(token);
      }
      const header = data.session_token_header || data.csrf_header || "";
      if (header) {
        sessionTokenHeader = String(header);
      }
      if (data.capabilities && data.capabilities.multipart_images) {
        imageTransport = "multipart";
      }
      if (data.image_transport === "multipart") imageTransport = "multipart";
    }

    function initialiseSessionToken() {
      const meta = document.querySelector('meta[name="lampyre-session-token"]');
      if (meta && meta.content) sessionToken = meta.content;
      if (window.LAMPYRE_SESSION_TOKEN) sessionToken = String(window.LAMPYRE_SESSION_TOKEN);
      if (window.LAMPYRE_SESSION_TOKEN_HEADER) sessionTokenHeader = String(window.LAMPYRE_SESSION_TOKEN_HEADER);
    }


