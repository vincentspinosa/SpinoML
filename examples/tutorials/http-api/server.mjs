// #region load
import { readFile } from "node:fs/promises";
import { Model, SpinoML, SpinoMLError } from "spinoml";

const text = await readFile("house-prices.json", "utf8");
const model = await Model.fromJSON(text);
await model.warmUp();
// #endregion

// #region schema
import Ajv from "ajv/dist/2020.js";
import addFormats from "ajv-formats";
import Fastify from "fastify";

const district = await model.toJsonSchema();
const ajv = new Ajv({ allErrors: true });
addFormats(ajv);

const server = Fastify();
server.setValidatorCompiler(({ schema }) => ajv.compile(schema));
server.get("/schema", () => district);
// #endregion

// #region predict
const districts = {
  type: "array",
  items: district,
  minItems: 1,
  maxItems: 1000,
};

server.post("/predict", { schema: { body: districts } }, async (request) => {
  const output = await model.predict(request.body, { metrics: false });
  return output.predictions.map((price, i) => ({
    price: Math.round(price),
    unusual: output.extrapolation.flagged[i],
  }));
});
// #endregion

// #region errors
server.setErrorHandler((error, request, reply) => {
  const refused = error.statusCode < 500 || error instanceof SpinoMLError;
  if (!refused) console.error(error);
  reply
    .status(refused ? 400 : 500)
    .send({ error: refused ? error.message : "The prediction failed." });
});
// #endregion

// #region start
for (const signal of ["SIGINT", "SIGTERM"]) {
  process.once(signal, async () => {
    await server.close();
    await SpinoML.close();
  });
}

const port = Number(process.env.PORT ?? 3000);
await server.listen({ port, host: "0.0.0.0" });
console.log("Ready on port", port);
// #endregion
