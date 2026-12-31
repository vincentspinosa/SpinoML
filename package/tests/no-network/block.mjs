// Preloaded with `node --import` (worker threads inherit it): every way out to the network throws,
// and each attempt is reported on stderr as "SPINOML-NETWORK-ATTEMPT <api>" (even if the error is caught).
import dns from "node:dns";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import tls from "node:tls";
import dgram from "node:dgram";

function blocked(api) {
  return function () {
    process.stderr.write(`SPINOML-NETWORK-ATTEMPT ${api}\n`);
    throw new Error(`network blocked (${api})`);
  };
}
net.connect = net.createConnection = blocked("net.connect");
net.Socket.prototype.connect = blocked("net.Socket.connect");
tls.connect = blocked("tls.connect");
http.request = http.get = blocked("http.request");
https.request = https.get = blocked("https.request");
dns.lookup = blocked("dns.lookup");
dns.resolve = blocked("dns.resolve");
dns.promises.lookup = blocked("dns.promises.lookup");
dns.promises.resolve = blocked("dns.promises.resolve");
dgram.createSocket = blocked("dgram.createSocket");
globalThis.fetch = blocked("fetch");
globalThis.WebSocket = blocked("WebSocket");
