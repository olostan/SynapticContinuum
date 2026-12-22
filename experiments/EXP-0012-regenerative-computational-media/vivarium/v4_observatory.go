package main

import (
	"embed"
	"fmt"
	"io/fs"
	"mime"
	"net/http"
	"path"
	"strings"
)

//go:embed all:observatory/dist
var observatoryEmbedFS embed.FS

const observatoryCSP = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'none'"

type observatoryAsset struct {
	data        []byte
	contentType string
	immutable   bool
}

type ObservatoryHandler struct {
	api    http.Handler
	assets map[string]observatoryAsset
}

func contentTypeForAsset(name string) string {
	ext := strings.ToLower(path.Ext(name))
	switch ext {
	case ".html":
		return "text/html; charset=utf-8"
	case ".js", ".mjs":
		return "application/javascript; charset=utf-8"
	case ".css":
		return "text/css; charset=utf-8"
	case ".svg":
		return "image/svg+xml"
	case ".json":
		return "application/json; charset=utf-8"
	case ".png":
		return "image/png"
	case ".woff2":
		return "font/woff2"
	case ".ico":
		return "image/x-icon"
	default:
		if ct := mime.TypeByExtension(ext); ct != "" {
			return ct
		}
		return "application/octet-stream"
	}
}

func NewObservatoryHandler(api http.Handler) (*ObservatoryHandler, error) {
	sub, err := fs.Sub(observatoryEmbedFS, "observatory/dist")
	if err != nil {
		return nil, fmt.Errorf("embed sub observatory/dist: %w", err)
	}
	assets := make(map[string]observatoryAsset)
	err = fs.WalkDir(sub, ".", func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		clean := path.Clean("/" + p)
		base := path.Base(clean)
		// Never serve dotfiles or source maps if any ever appear.
		if strings.HasPrefix(base, ".") || strings.HasSuffix(base, ".map") {
			return nil
		}
		data, rerr := fs.ReadFile(sub, p)
		if rerr != nil {
			return rerr
		}
		assets[clean] = observatoryAsset{
			data:        data,
			contentType: contentTypeForAsset(clean),
			immutable:   strings.HasPrefix(clean, "/assets/"),
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("walk embedded observatory/dist: %w", err)
	}
	if _, ok := assets["/index.html"]; !ok {
		return nil, fmt.Errorf("embedded observatory/dist/index.html missing")
	}
	return &ObservatoryHandler{api: api, assets: assets}, nil
}

func setObservatorySecurityHeaders(w http.ResponseWriter, immutable bool) {
	h := w.Header()
	h.Set("Content-Security-Policy", observatoryCSP)
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("X-Frame-Options", "DENY")
	h.Set("Referrer-Policy", "no-referrer")
	h.Set("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
	if immutable {
		h.Set("Cache-Control", "public, max-age=31536000, immutable")
	} else {
		h.Set("Cache-Control", "no-store")
	}
}

func isSuspiciousPath(rawPath, urlPath string) bool {
	for _, s := range []string{rawPath, urlPath} {
		if s == "" {
			continue
		}
		low := strings.ToLower(s)
		if strings.Contains(low, "..") ||
			strings.Contains(low, "\\") ||
			strings.Contains(low, "\x00") ||
			strings.Contains(low, "%2e") ||
			strings.Contains(low, "%2f") ||
			strings.Contains(low, "%5c") ||
			strings.Contains(low, "%00") {
			return true
		}
	}
	return false
}

func (oh *ObservatoryHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if isSuspiciousPath(r.URL.RawPath, r.URL.Path) {
		setObservatorySecurityHeaders(w, false)
		writeAPIError(w, http.StatusBadRequest, "invalid_path", "path traversal or encoded separator rejected", nil)
		return
	}

	// Strictly read-only on ALL observatory and API routes.
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		setObservatorySecurityHeaders(w, false)
		writeAPIError(
			w,
			http.StatusMethodNotAllowed,
			"method_not_allowed",
			fmt.Sprintf("HTTP %s is not allowed; V4 observatory is strictly read-only", r.Method),
			map[string]string{"method": r.Method, "allowed": "GET, HEAD"},
		)
		return
	}

	// Forward all /api/* requests unchanged to the read-only V4 API handler.
	if strings.HasPrefix(r.URL.Path, "/api/") {
		oh.api.ServeHTTP(w, r)
		return
	}

	clean := path.Clean(r.URL.Path)
	if !strings.HasPrefix(clean, "/") {
		clean = "/" + clean
	}

	// Exact allowlisted static assets only; "/" and "/observatory" map to index.html.
	lookup := clean
	if lookup == "/" || lookup == "/observatory" || lookup == "/observatory/" {
		lookup = "/index.html"
	} else if strings.HasPrefix(lookup, "/observatory/") {
		lookup = strings.TrimPrefix(lookup, "/observatory")
		if lookup == "" || lookup == "/" {
			lookup = "/index.html"
		}
	}

	asset, ok := oh.assets[lookup]
	if !ok {
		setObservatorySecurityHeaders(w, false)
		writeAPIError(w, http.StatusNotFound, "not_found", "static asset not found", map[string]string{"path": r.URL.Path})
		return
	}

	setObservatorySecurityHeaders(w, asset.immutable)
	w.Header().Set("Content-Type", asset.contentType)
	w.WriteHeader(http.StatusOK)
	if r.Method == http.MethodHead {
		return
	}
	_, _ = w.Write(asset.data)
}
