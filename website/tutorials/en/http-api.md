A model in a file helps nobody. In this tutorial, you put the model of the first tutorial behind an HTTP API: any program can send the description of a district, and receive a price.

## What you will build {#result}

A small server, in one file. You send it districts:

{{file districts.json}}

And it answers:

{{output predict}}

It refuses incomplete requests with a clear message, stops cleanly, and is ready for Docker.

**Time:** about 15 minutes.

## Before you start {#before}

You need the file `house-prices.json`, made by the first tutorial: [Predict house prices](#/tutorials/house-prices). Work in the same folder, and add three packages:

```bash
npm install fastify ajv ajv-formats
```

- **Fastify** is a web server. SpinoML works with any other: Express, Next.js, or Node.js alone.
- **Ajv** checks that a request has the right shape.

Create an empty file, `server.mjs`, and add the code of each step at its end.

## 1. Load the model {#step-1}

{{code load}}

- **The model is loaded once**, when the server starts. Not at every request.
- **`Model.fromJSON`** reads a model from a text. Here, the text comes from a file. It could come from a database or from object storage: nothing else would change.
- **`warmUp`** sends the model to the worker threads. Without it, the first visitor would wait for that.

## 2. Say what a request must hold {#step-2}

You could write by hand the list of the columns and their types. The model already knows them:

{{code schema}}

`toJsonSchema` describes one district as a [JSON Schema](https://json-schema.org), a standard format. Part of what `GET /schema` answers:

{{output schema}}

The model says that `total_bedrooms` can be missing, since a step of its preparation fills it. If you train a new model with other columns, the schema follows: there is nothing to change here.

`setValidatorCompiler` tells Fastify to check the requests with this version of Ajv, which knows the format of the schema.

## 3. Predict {#step-3}

{{code predict}}

- **The districts are sent as they are in the file.** The model fills the missing values and prepares the numbers itself, as it did in the training. Never do it in your server.
- **A request is a list of districts.** One call with 100 districts is much faster than 100 calls.
- **`maxItems` sets a limit.** Never let a visitor choose how much work your server does.
- **`metrics: false`** skips a computation that is useless here: nobody knows the real price.
- **`unusual`** is `true` for a district unlike those the model learned from. Show it to your users: such a price deserves less trust.

## 4. Answer clearly when something is wrong {#step-4}

{{code errors}}

There are two kinds of errors:

- **The request is wrong.** The answer has the status 400, and says what to correct. `SpinoMLError` is the parent of every error of SpinoML, and its messages are written for people.
- **The server has a problem.** The answer has the status 500 and says nothing more: the details go to your logs, not to the visitor.

## 5. Start, and stop {#step-5}

{{code start}}

When a server is replaced by a new version, it receives the signal `SIGTERM`. `server.close()` lets the requests in progress finish, and `SpinoML.close()` stops the worker threads.

Start it:

```bash
node server.mjs
```

{{output start}}

## 6. Try it {#step-6}

Save the two districts shown at the top of this page in a file, `districts.json`. In another terminal, in the same folder:

```bash
curl -X POST http://localhost:3000/predict -H "content-type: application/json" -d @districts.json
```

{{output predict}}

Now remove the line `median_income` of the first district, save, and send the file again:

{{output refused}}

## 7. Put it in a container {#step-7}

If you use Docker, this file, named `Dockerfile`, is enough:

{{file Dockerfile}}

```bash
docker build -t house-prices .
docker run -p 3000:3000 house-prices
```

SpinoML has no native part to compile, so a small image is enough.

If you limit the processors of the container, tell SpinoML at the top of `server.mjs`, before the model is loaded: `SpinoML.configure({ workers: 2 })`.

## Check your result {#check}

| Request | Status | Answer |
|---|---|---|
| The two districts | 200 | 289,977 and 68,636 dollars |
| A district without `median_income` | 400 | The message names the column |

## The complete script {#script}

{{script}}

## Before you open it to the world {#world}

This server answers anyone who can reach it. For a public service, also add what any API needs: who has the right to call it, how many times per minute, and an encrypted connection (HTTPS).

## Going further {#further}

- **Change the model without stopping the server:** load the new one, call its `warmUp`, then replace the variable.
- **With another framework:** [An HTTP API](#/docs/integrate/http-api) shows Express, and Node.js alone.
- **Keep the model in a database:** [Store models and datasets](#/docs/integrate/storage).
- **More requests per second:** [Speed and memory](#/docs/integrate/performance).
- **Choose where to run it:** [Deploy](#/docs/integrate/deploy).
