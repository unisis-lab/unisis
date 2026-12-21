# Renderer integration evidence

## Configuration experience

The backend revision, renderer build/app path, example, backend, and effective
configuration define the result. `UNISIS_CONFIG`, `UNISIS_DISABLE_UNITY`, and
explicit CLI defaults can override file settings. Standard TCP is 9888 and mesh
HTTP is 9889. The installed app's adjacent `connections.yaml` is independent of
the source checkout's file; a running app can retain its previous configuration.
See [renderer installation constraints](../../unisis-setup/SKILL.md#assets-and-renderer).

Multiple Unity apps can share a bundle identifier, so the full installed path
identifies the intended build.
Backend imports, compilation, and mesh loading can outlast a short physics run.
Diagnostic monkeypatches or configuration overrides change the baseline result.

## Result boundaries

| Outcome | Evidence and limitations |
| --- | --- |
| Backend listening | Effective address in the current run's log |
| App startup | Loaded configuration and responsive window; an existing process alone is insufficient |
| Connection | A new TCP connection in the backend log |
| Scene synchronization | Requested robot/target and changing poses; a disconnected app can show a cached scene |
| Mesh loading | Client log source distinguishes cache hits from backend file/HTTP loading |
| Camera return | Fresh timestamped RGB data returned to Python; preview and old PNG files are insufficient |
| Depth or semantics | Their own returned outputs; RGB success does not establish either |
| Reconnection | A new connection and restored scene/motion after renderer restart against the same backend |

Warm-cache display does not establish first-load behavior. Isolated or backed-up
caches preserve user state while distinguishing the two conditions. Fresh camera
contents and timestamps prevent stale output from being mistaken for a new frame.

## Reliable conclusions

Backend and renderer logs from the same run, the actual renderer-reported log
path, app build, overrides, cache condition, and output timestamps make evidence
attributable. Results for an old build do not validate changed Unity sources.
Existing processes and ports may belong to unrelated work; only owned test
processes are disposable. Temporary workarounds and unresolved hypotheses are not
established renderer behavior.
