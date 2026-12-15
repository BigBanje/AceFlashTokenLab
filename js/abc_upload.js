import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "ACEFlashTokenLab.ABCUpload",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "ACEFlashLoadABCFile") {
            return;
        }
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const fileWidget = this.widgets?.find((w) => w.name === "abc_file");
            if (!fileWidget) {
                return result;
            }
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
                    body.append("image", file, file.name);
                    body.append("type", "input");
                    body.append("overwrite", "true");
                    const resp = await api.fetchApi("/upload/image", { method: "POST", body });
                    if (!resp.ok) {
                        throw new Error(`Upload failed (${resp.status})`);
                    }
                    const data = await resp.json();
                    const uploadedName = data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
                    if (Array.isArray(fileWidget.options?.values) && !fileWidget.options.values.includes(uploadedName)) {
                        fileWidget.options.values.push(uploadedName);
                    }
                    fileWidget.value = uploadedName;
                    fileWidget.callback?.(uploadedName);
                    app.graph.setDirtyCanvas(true, true);
                } catch (err) {
                    alert("Could not upload ABC file: " + (err?.message || err));
                } finally {
                    fileInput.value = "";
                }
            });

            this.addWidget("button", "Upload .abc file", null, () => {
                fileInput.click();
            });
            return result;
        };
    },
});
