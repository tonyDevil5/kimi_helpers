import fs from "node:fs/promises";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

// Resolve the library beside the runner when using the bundled workspace Node.
const { Workbook, SpreadsheetFile } = await import("@oai/artifact-tool").catch((error) => {
  if (error.code !== "ERR_MODULE_NOT_FOUND") throw error;
  const installed = createRequire(process.execPath).resolve("@oai/artifact-tool");
  return import(pathToFileURL(installed).href);
});

const [input, output] = process.argv.slice(2);
const data = JSON.parse(await fs.readFile(input, "utf8"));
const workbook = Workbook.create();

function addHistory(name, title, source, history) {
  const sheet = workbook.worksheets.add(name);
  const width = history.columns.length + 1;
  const bodyHeight = history.dates.length;
  sheet.showGridLines = false;
  const used = sheet.getRangeByIndexes(1, 1, bodyHeight + 5, width);
  used.format.font = { name: "Helvetica Neue", size: 10, color: "#233B50" };
  used.format.verticalAlignment = "center";
  used.format.rowHeight = 14;
  used.format.columnWidth = name === "Spot quotes" ? 22 : 14;
  sheet.getRange("A:A").format.columnWidth = 2.83203125;
  sheet.getRange("B:B").format.columnWidth = 16;
  sheet.getRange("B2:B3").values = [[title], [name]];
  sheet.getRange("B5").values = [[source]];
  sheet.getRange("B2").format.font = { name: "Helvetica Neue", size: 14, bold: true, color: "#233B50" };
  sheet.getRange("B2").format.rowHeight = 20;
  sheet.getRangeByIndexes(1, 1, 1, width).format.borders = {
    bottom: { style: "thin", color: "#C8D8E3" },
  };
  const headers = sheet.getRangeByIndexes(5, 1, 1, width);
  headers.values = [["Date", ...history.columns]];
  headers.format.fill = "#233B50";
  headers.format.font = { name: "Helvetica Neue", size: 10, bold: true, color: "#FFFFFF" };
  headers.format.horizontalAlignment = "center";
  sheet.getRangeByIndexes(6, 1, bodyHeight, width).values = history.dates.map((date, i) => [
    new Date(date + "T00:00:00Z"),
    ...history.rates[i],
  ]);
  sheet.getRangeByIndexes(6, 1, bodyHeight, 1).setNumberFormat("yyyy-mm-dd");
  const rates = sheet.getRangeByIndexes(6, 2, bodyHeight, width - 1);
  rates.setNumberFormat("0.0000%");
  rates.format.horizontalAlignment = "right";
  sheet.freezePanes.freezeRows(6);
}

addHistory("Forward rates", data.title + " forward par rates", data.model, data.forwards);
addHistory("Spot quotes", data.title + " spot swap inputs", "Bloomberg PX_LAST", data.spot);
workbook.recalculate();

if (process.env.SOFR_WORKBOOK_PREVIEW_DIR) {
  for (const sheetName of ["Forward rates", "Spot quotes"]) {
    const preview = await workbook.render({ sheetName, range: "A1:H12", format: "png", scale: 1 });
    await fs.writeFile(
      new URL(encodeURIComponent(sheetName) + ".png", pathToFileURL(process.env.SOFR_WORKBOOK_PREVIEW_DIR + "/")),
      new Uint8Array(await preview.arrayBuffer()),
    );
  }
}

const file = await SpreadsheetFile.exportXlsx(workbook);
await file.save(output);
