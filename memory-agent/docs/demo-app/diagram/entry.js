import { convertToExcalidrawElements, exportToSvg, serializeAsJSON } from "@excalidraw/excalidraw";
import skeleton from "./scene.js";
window.EXCALIDRAW_ASSET_PATH = "/node_modules/@excalidraw/excalidraw/dist/prod/";
window.run = async () => {
  const elements = convertToExcalidrawElements(skeleton, { regenerateIds: false });
  const appState = { exportBackground: true, viewBackgroundColor: "#ffffff", exportWithDarkMode: false, exportPadding: 24 };
  const svg = await exportToSvg({ elements, appState, files: null });
  return { svg: svg.outerHTML, json: serializeAsJSON(elements, { viewBackgroundColor: "#ffffff", gridSize: null }, {}, "local") };
};
window.ready = true;
