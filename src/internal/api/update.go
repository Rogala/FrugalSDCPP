package api

import (
	"encoding/json"
	"errors"
	"net/http"

	"frugalsdcpp/internal/engine"
	"frugalsdcpp/internal/update"
)

// updateAPI: GET update tells what is known; POST update/look asks GitHub now, update/check switches the look at the
// start on or off, update/start downloads the new version and puts it in place.
func (s *Server) updateAPI(w http.ResponseWriter, r *http.Request, path string) {
	if s.Updater == nil {
		httpError(w, http.StatusNotFound, errors.New("no updates: the engine has no settings"))
		return
	}
	switch {
	case path == "" && r.Method == http.MethodGet:
	case path == "look" && r.Method == http.MethodPost:
		if err := s.Updater.Look(r.Context()); err != nil {
			httpError(w, http.StatusBadGateway, err)
			return
		}
	case path == "check" && r.Method == http.MethodPost:
		var req struct {
			On bool `json:"on"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<10)).Decode(&req); err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		s.mu.Lock()
		err := engine.SaveCheckUpdates(s.ConfigPath, req.On)
		s.mu.Unlock()
		if err != nil {
			httpError(w, http.StatusInternalServerError, err)
			return
		}
		s.Updater.SetCheck(req.On)
	case path == "start" && r.Method == http.MethodPost:
		if err := s.Updater.Start(update.Hooks{Busy: s.anyWork, Stop: s.stopForUpdate, Restart: s.Restart}); err != nil {
			httpError(w, http.StatusConflict, err)
			return
		}
	default:
		httpError(w, http.StatusNotFound, errors.New("not found"))
		return
	}
	writeJSON(w, s.Updater.Status())
}

// anyWork: a restart now would spoil a picture, a video, a quantization or a download.
func (s *Server) anyWork() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.generating() || s.quant.Busy() || s.down.Progress().State == "downloading" || s.video.down.Progress().State == "downloading"
}

func (s *Server) stopForUpdate() {
	s.mu.Lock() // nothing starts an engine any more: the program restarts in a moment
	if s.Engine != nil {
		s.Engine.Stop()
	}
}
