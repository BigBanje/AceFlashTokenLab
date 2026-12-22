import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "ACEFlashTokenLab.UI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "ACEFlashGuidedGenerator") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const result = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

                const statusWidget = {
                    name: "imported_song_status",
                    type: "ACE_IMPORT_STATUS",
                    value: "",
                    serialize: false,
                    options: { serialize: false },
                    computeSize: () => [0, 20],
                    draw(ctx, node, width, y, height) {
                        if (!this.value) return;
                        ctx.save();
                        ctx.font = "11px sans-serif";
                        ctx.fillStyle = "#9fd8a6";
                        ctx.textBaseline = "middle";
                        ctx.fillText(this.value, 14, y + height * 0.5, Math.max(40, width - 28));
                        ctx.restore();
                    },
                };

                const fileInput = document.createElement("input");
                fileInput.type = "file";
                fileInput.accept = ".flac,.json,audio/flac,application/json";
                fileInput.style.display = "none";
                document.body.appendChild(fileInput);

                fileInput.addEventListener("change", async () => {
                    const file = fileInput.files?.[0];
                    if (!file) return;
                    try {
                        const body = new FormData();
                        body.append("file", file, file.name);
                        const resp = await api.fetchApi("/ace_flash_token_lab/inspect_song_settings", {
                            method: "POST",
                            body,
                        });
                        const data = await resp.json();
                        if (!resp.ok) throw new Error(data?.error || `Import failed (${resp.status})`);
                        const gs = data.generation_settings || {};

                        const setWidget = (name, val) => {
                            if (val === undefined || val === null) return;
                            const w = this.widgets?.find((x) => x.name === name);
                            if (!w) return;
                            if (Array.isArray(w.options?.values) && !w.options.values.includes(val)) {
                                return;
                            }
                            w.value = val;
                            w.callback?.(val);
                        };

                        setWidget("caption", gs.caption);
                        setWidget("negative_caption", gs.negative_caption);
                        setWidget("lyrics", gs.lyrics);
                        setWidget("duration", gs.duration);
                        setWidget("bpm", gs.bpm);
                        setWidget("key", gs.key);
                        setWidget("time_signature", gs.time_signature);
                        setWidget("language", gs.language);
                        setWidget("seed", gs.seed);
                        setWidget("style_strength", gs.style_strength);
                        setWidget("score_adherence", gs.score_adherence);
                        setWidget("score_adherence_mode", gs.score_adherence_mode);

                        const parts = [`Imported ${data.filename || file.name}`];
                        if (gs.seed !== undefined) parts.push(`seed ${gs.seed}`);
                        if (Number(gs.style_strength) > 0) parts.push(`style ${gs.style_strength}`);
                        if (data.badge) parts.push(data.badge.replace(/ · (repaint-ready|tokens only.*)$/, ""));
                        if (data.used_abc) parts.push("used .abc");
                        statusWidget.value = parts.join(" · ");
                        app.graph.setDirtyCanvas(true, true);
                    } catch (err) {
                        alert("Could not import settings from song: " + (err?.message || err));
                    } finally {
                        fileInput.value = "";
                    }
                });

                const importBtn = this.addWidget("button", "Import settings from song (.flac)", null, () =>
                    fileInput.click()
                );
                importBtn.serialize = false;
                this.addCustomWidget(statusWidget);

                const origRemoved = this.onRemoved;
                this.onRemoved = function () {
                    fileInput.remove();
                    return origRemoved ? origRemoved.apply(this, arguments) : undefined;
                };
                return result;
            };
            return;
        }

        if (nodeData.name === "ACEFlashLoadTokenBundle") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const result = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                const fileWidget = this.widgets?.find((w) => w.name === "token_file");
                if (!fileWidget) return result;

                const infoWidget = {
                    name: "token_meta_preview",
                    type: "ACE_TOKEN_META",
                    value: "",
                    hasLatent: false,
                    serialize: false,
                    options: { serialize: false },
                    computeSize: () => [0, 22],
                    draw(ctx, node, width, y, height) {
                        const text = this.value || "No song selected (pick one above or upload a .flac)";
                        ctx.save();
                        ctx.font = "11px sans-serif";
                        ctx.fillStyle = !this.value ? "#888" : this.hasLatent ? "#9fd8a6" : "#e5c07b";
                        ctx.textBaseline = "middle";
                        ctx.fillText(text, 14, y + height * 0.5, Math.max(40, width - 28));
                        ctx.restore();
                    },
                };

                const refreshInfo = async (name) => {
                    if (!name || name === "(none)") {
                        infoWidget.value = "";
                        infoWidget.hasLatent = false;
                        app.graph.setDirtyCanvas(true, true);
                        return;
                    }
                    try {
                        const resp = await api.fetchApi(`/ace_flash_token_lab/token_info?name=${encodeURIComponent(name)}`);
                        if (resp.ok) {
                            const data = await resp.json();
                            infoWidget.value = data.badge || "";
                            infoWidget.hasLatent = Boolean(data.has_latent);
                            app.graph.setDirtyCanvas(true, true);
                        }
                    } catch {
                        // Ignore silently if route unavailable.
                    }
                };

                const origCallback = fileWidget.callback;
                fileWidget.callback = function (val) {
                    const r = origCallback ? origCallback.apply(this, arguments) : undefined;
                    refreshInfo(val);
                    return r;
                };

                const refreshTakes = async (selectNewest = false) => {
                    try {
                        const resp = await api.fetchApi("/ace_flash_token_lab/list_tokens");
                        if (!resp.ok) return;
                        const data = await resp.json();
                        const files = Array.isArray(data.files) && data.files.length ? data.files : ["(none)"];
                        if (fileWidget.options) fileWidget.options.values = files;
                        if (selectNewest || !files.includes(fileWidget.value)) {
                            fileWidget.value = files[0];
                            fileWidget.callback?.(fileWidget.value);
                        } else {
                            await refreshInfo(fileWidget.value);
                        }
                        app.graph.setDirtyCanvas(true, true);
                    } catch {
                        // Ignore silently if route unavailable.
                    }
                };

                const songInput = document.createElement("input");
                songInput.type = "file";
                songInput.accept = ".flac,.json,audio/flac,application/json";
                songInput.style.display = "none";
                document.body.appendChild(songInput);

                songInput.addEventListener("change", async () => {
                    const file = songInput.files?.[0];
                    if (!file) return;
                    try {
                        const body = new FormData();
                        body.append("file", file, file.name);
                        const resp = await api.fetchApi("/ace_flash_token_lab/upload_song", {
                            method: "POST",
                            body,
                        });
                        const data = await resp.json();
                        if (!resp.ok) throw new Error(data?.error || `Upload failed (${resp.status})`);
                        const uploadedName = data.name;
                        if (Array.isArray(fileWidget.options?.values)) {
                            const cleanVals = fileWidget.options.values.filter((v) => v !== "(none)" && v !== uploadedName);
                            fileWidget.options.values = [uploadedName, ...cleanVals];
                        }
                        fileWidget.value = uploadedName;
                        infoWidget.value = data.badge || "";
                        infoWidget.hasLatent = Boolean(data.has_latent);
                        if (origCallback) origCallback.call(fileWidget, uploadedName);
                        app.graph.setDirtyCanvas(true, true);
                    } catch (err) {
                        alert("Could not upload song take: " + (err?.message || err));
                    } finally {
                        songInput.value = "";
                    }
                });

                const uploadBtn = this.addWidget("button", "Upload song (.flac)", null, () => songInput.click());
                uploadBtn.serialize = false;

                const btn = this.addWidget("button", "Refresh songs (newest first)", null, () => {
                    refreshTakes(true);
                });
                btn.serialize = false;
                this.addCustomWidget(infoWidget);

                const origConfigure = this.onConfigure;
                this.onConfigure = function () {
                    const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
                    setTimeout(() => refreshInfo(fileWidget.value), 50);
                    return r;
                };
                const origRemoved = this.onRemoved;
                this.onRemoved = function () {
                    songInput.remove();
                    return origRemoved ? origRemoved.apply(this, arguments) : undefined;
                };
                setTimeout(() => refreshInfo(fileWidget.value), 50);
                return result;
            };
            return;
        }

        if (nodeData.name === "ACEFlashSectionRepaint") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const result = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                const fillBtn = this.addWidget("button", "Load lyrics & caption from take", null, async () => {
                    try {
                        const inp = this.inputs?.find((i) => i.name === "token_bundle");
                        const linkId = inp?.link;
                        const link = linkId != null ? app.graph.links?.[linkId] : null;
                        const srcNode = link ? app.graph.getNodeById(link.origin_id) : null;
                        const fileWidget = srcNode?.widgets?.find((w) => w.name === "token_file");
                        const fileName = fileWidget?.value;
                        if (!fileName || fileName === "(none)") {
                            alert("Pick a saved take on 'Load Token Bundle' first (click 'Refresh takes').");
                            return;
                        }
                        const resp = await api.fetchApi(`/ace_flash_token_lab/token_info?name=${encodeURIComponent(fileName)}`);
                        if (!resp.ok) throw new Error(`Could not read take (${resp.status})`);
                        const data = await resp.json();
                        const lyricsWidget = this.widgets?.find((w) => w.name === "lyrics");
                        const captionWidget = this.widgets?.find((w) => w.name === "caption");
                        if (lyricsWidget && typeof data.lyrics === "string") {
                            lyricsWidget.value = data.lyrics;
                            lyricsWidget.callback?.(data.lyrics);
                        }
                        if (captionWidget && typeof data.caption === "string") {
                            captionWidget.value = data.caption;
                            captionWidget.callback?.(data.caption);
                        }
                        app.graph.setDirtyCanvas(true, true);
                    } catch (err) {
                        alert("Could not load text from take: " + (err?.message || err));
                    }
                });
                fillBtn.serialize = false;
                return result;
            };
            return;
        }

        if (nodeData.name !== "ACEFlashLoadABCFile") {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const fileWidget = this.widgets?.find((w) => w.name === "abc_file");
            if (!fileWidget) return result;

            const infoWidget = {
                name: "abc_meta_preview",
                type: "ACE_ABC_META",
                value: "",
                serialize: false,
                options: { serialize: false },
                computeSize: () => [0, 22],
                draw(ctx, node, width, y, height) {
                    const text = this.value || "No .abc selected (upload or pick one above)";
                    ctx.save();
                    ctx.font = "11px sans-serif";
                    ctx.fillStyle = this.value ? "#9fd8a6" : "#888";
                    ctx.textBaseline = "middle";
                    ctx.fillText(text, 14, y + height * 0.5, Math.max(40, width - 28));
                    ctx.restore();
                },
            };

            const refreshInfo = async (name) => {
                if (!name || name === "(none)") {
                    infoWidget.value = "";
                    app.graph.setDirtyCanvas(true, true);
                    return;
                }
                try {
                    const resp = await api.fetchApi(`/ace_flash_token_lab/abc_info?name=${encodeURIComponent(name)}`);
                    if (resp.ok) {
                        const data = await resp.json();
                        infoWidget.value = data.badge || "Loaded (no Q:/K:/M: headers found)";
                        app.graph.setDirtyCanvas(true, true);
                    }
                } catch {}
            };

            const origCallback = fileWidget.callback;
            fileWidget.callback = function (val) {
                const r = origCallback ? origCallback.apply(this, arguments) : undefined;
                refreshInfo(val);
                return r;
            };

            const fileInput = document.createElement("input");
            fileInput.type = "file";
            fileInput.accept = ".abc,.txt,text/plain";
            fileInput.style.display = "none";
            document.body.appendChild(fileInput);

            fileInput.addEventListener("change", async () => {
                const file = fileInput.files?.[0];
                if (!file) return;
                try {
                    const body = new FormData();
                    body.append("file", file, file.name);
                    let resp = await api.fetchApi("/ace_flash_token_lab/upload_abc", { method: "POST", body });
                    let uploadedName = "";
                    let badge = "";
                    if (resp.ok) {
                        const data = await resp.json();
                        uploadedName = data.name;
                        badge = data.badge || "";
                    } else if (resp.status === 404) {
                        const fallback = new FormData();
                        fallback.append("image", file, file.name);
                        fallback.append("type", "input");
                        fallback.append("overwrite", "true");
                        resp = await api.fetchApi("/upload/image", { method: "POST", body: fallback });
                        if (!resp.ok) throw new Error(`Upload failed (${resp.status})`);
                        const data = await resp.json();
                        uploadedName = data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
                    } else {
                        let msg = `Upload failed (${resp.status})`;
                        try {
                            const errData = await resp.json();
                            if (errData?.error) msg = errData.error;
                        } catch {}
                        throw new Error(msg);
                    }

                    if (Array.isArray(fileWidget.options?.values) && !fileWidget.options.values.includes(uploadedName)) {
                        fileWidget.options.values.push(uploadedName);
                    }
                    fileWidget.value = uploadedName;
                    if (badge) {
                        infoWidget.value = badge;
                    } else {
                        await refreshInfo(uploadedName);
                    }
                    if (origCallback) origCallback.call(fileWidget, uploadedName);
                    app.graph.setDirtyCanvas(true, true);
                } catch (err) {
                    alert("Could not upload ABC file: " + (err?.message || err));
                } finally {
                    fileInput.value = "";
                }
            });

            const uploadBtn = this.addWidget("button", "Upload .abc file", null, () => fileInput.click());
            uploadBtn.serialize = false;
            this.addCustomWidget(infoWidget);

            const origConfigure = this.onConfigure;
            this.onConfigure = function () {
                const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
                setTimeout(() => refreshInfo(fileWidget.value), 50);
                return r;
            };
            const origRemoved = this.onRemoved;
            this.onRemoved = function () {
                fileInput.remove();
                return origRemoved ? origRemoved.apply(this, arguments) : undefined;
            };

            setTimeout(() => refreshInfo(fileWidget.value), 50);
            return result;
        };
    },
});
