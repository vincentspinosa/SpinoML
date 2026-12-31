// A prediction API: npm start
//   GET  /schema    what one row must hold, as a JSON Schema
//   POST /predict   one row or an array of rows, in JSON
import http from "node:http";
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";
import { Model } from "spinoml";

const model = await Model.load("model.json");
await model.warmUp();
const rowSchema = await model.toJsonSchema();
const ajv = new Ajv2020();
addFormats(ajv);
const isValid = ajv.compile({ anyOf: [rowSchema, { type: "array", items: rowSchema, minItems: 1, maxItems: 1000 }] });

const send = (response, status, body) => {
  response.writeHead(status, { "content-type": "application/json" });
  response.end(JSON.stringify(body));
};

async function readJson(request) {
  const parts = [];
  let size = 0;
  for await (const part of request) {
    size += part.length;
    if (size > 1_000_000) throw new Error("The request is too large.");
    parts.push(part);
  }
  return JSON.parse(Buffer.concat(parts).toString("utf8"));
}

const server = http.createServer(async (request, response) => {
  if (request.method === "GET" && request.url === "/schema") return send(response, 200, rowSchema);
  if (request.method !== "POST" || request.url !== "/predict") return send(response, 404, { error: "Not found" });
  let rows;
  try {
    rows = await readJson(request);
  } catch (error) {
    return send(response, 400, { error: error.message });
  }
  if (!isValid(rows)) return send(response, 400, { error: "The rows do not match GET /schema", details: isValid.errors });
  try {
    const output = await model.predict(rows, { metrics: false });
    send(response, 200, {
      predictions: output.predictions,
      classLabels: output.classLabels,
      probabilities: output.proba,
      unusual: output.extrapolation.flagged, // rows unlike those the model learned from
    });
  } catch (error) {
    console.error(error);
    send(response, 500, { error: "The prediction failed." });
  }
});
server.listen(Number(process.env.PORT ?? 3000), () => console.log(`Listening on port ${server.address().port}`));
