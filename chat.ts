// Chat com memória (exercício 2) e comparativo de prompt caching.
//
//   npm run chat                 conversa no terminal; ao sair grava resultados/chat-<data>.md
//   ESTRATEGIA=1 npm run chat    escolhe a estratégia (1 a 4, padrão 3)
//   npm run chat:comparar        mesma conversa nas 4 estratégias; grava resultados/cache-<data>.md
import Anthropic from "@anthropic-ai/sdk";
import { zodOutputFormat } from "@anthropic-ai/sdk/helpers/zod";
import * as readline from "node:readline/promises";
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { FAQ, SYSTEM, Resposta, custo, type Uso } from "./base.ts";

const MODELO = process.env.MODELO ?? "claude-haiku-5-5";
const client = new Anthropic();

type Estrategia = { nome: string; cacheSystem: boolean; cacheHistorico: boolean; janela?: number };
const ESTRATEGIAS: Estrategia[] = [
  { nome: "Sem cache", cacheSystem: false, cacheHistorico: false },
  { nome: "Cache no prompt + FAQ", cacheSystem: true, cacheHistorico: false },
  { nome: "Cache no prompt + FAQ + histórico", cacheSystem: true, cacheHistorico: true },
  // Janela: só as últimas 10 mensagens + a pergunta atual vão para a API
  { nome: "Janela de 10 mensagens + cache em tudo", cacheSystem: true, cacheHistorico: true, janela: 10 },
];

type Turno = {
  pergunta: string;
  resposta: string;
  coveredByFaq: boolean;
  ticketDraft: { title: string; description: string; maintenanceId: number | null } | null;
  uso: Uso;
  us: number;
  mensagensEnviadas: number;
};

// Depois de 3 respostas seguidas sem cobertura do FAQ, a conversa fecha e o usuário vai para o chamado
const LIMITE_SEM_RESPOSTA = 3;

// Uma etiqueta por execução no início do prompt isola o cache: sem ela, uma estratégia leria o cache
// gravado pela anterior (mesmo prefixo) e a comparação ficaria injusta.
async function responder(history: Anthropic.MessageParam[], e: Estrategia, etiqueta: string) {
  // slice(-(janela + 1)) começa sempre numa mensagem do usuário (o histórico alterna user/assistant)
  const enviadas = e.janela ? history.slice(-(e.janela + 1)) : history;
  const messages = enviadas.map((m, i): Anthropic.MessageParam => {
    if (!e.cacheHistorico || i !== enviadas.length - 1) return m;
    // Ponto de cache na última pergunta: na próxima volta, tudo até aqui é lido do cache
    return { role: m.role, content: [{ type: "text", text: m.content as string, cache_control: { type: "ephemeral" } }] };
  });

  const res = await client.messages.parse({
    model: MODELO,
    max_tokens: 1024,
    output_config: { effort: "low", format: zodOutputFormat(Resposta) },
    system: [
      {
        type: "text",
        text: `[${etiqueta}]\n${SYSTEM}\n\n<faq>\n${FAQ}\n</faq>`,
        ...(e.cacheSystem ? { cache_control: { type: "ephemeral" as const } } : {}),
      },
    ],
    messages,
  });
  if (!res.parsed_output) throw new Error(`Sem resposta estruturada (stop_reason: ${res.stop_reason})`);

  const uso: Uso = {
    entrada: res.usage.input_tokens,
    cacheLeitura: res.usage.cache_read_input_tokens ?? 0,
    cacheGravacao: res.usage.cache_creation_input_tokens ?? 0,
    saida: res.usage.output_tokens,
  };
  return { parsed: res.parsed_output, content: res.content, uso, mensagensEnviadas: messages.length };
}

// Simula a tabela assistant_message: cada pergunta e resposta fica gravada, mesmo depois que a conversa
// fecha. O modelo não recebe isso de volta; serve para conferir respostas, anexar ao chamado e medir.
function gravar(conversationId: string, t: Turno) {
  mkdirSync("resultados", { recursive: true });
  const linha = { conversationId, em: new Date().toISOString(), modelo: MODELO, ...t };
  appendFileSync("resultados/conversas.jsonl", JSON.stringify(linha) + "\n");
}

type Opcoes = { gravar?: boolean; encerrarAposFalhas?: boolean; aoResponder?: (t: Turno) => void };

async function conversar(perguntas: AsyncIterable<string> | string[], e: Estrategia, op: Opcoes = {}) {
  const etiqueta = `execução ${Date.now()}`;
  const conversationId = randomUUID();
  const history: Anthropic.MessageParam[] = [];
  const turnos: Turno[] = [];
  let semResposta = 0;
  let encerrada = false;
  for await (const pergunta of perguntas) {
    history.push({ role: "user", content: pergunta });
    const r = await responder(history, e, etiqueta);
    // Guarda a resposta inteira (o JSON do structured output) para a próxima volta ter o contexto
    history.push({ role: "assistant", content: r.content });
    const t: Turno = {
      pergunta,
      resposta: r.parsed.answer,
      coveredByFaq: r.parsed.coveredByFaq,
      ticketDraft: r.parsed.showTicketButton ? r.parsed.ticketDraft : null,
      uso: r.uso,
      us: custo(r.uso, MODELO),
      mensagensEnviadas: r.mensagensEnviadas,
    };
    turnos.push(t);
    if (op.gravar) gravar(conversationId, t);
    op.aoResponder?.(t);

    semResposta = t.coveredByFaq ? 0 : semResposta + 1;
    if (op.encerrarAposFalhas && semResposta >= LIMITE_SEM_RESPOSTA) {
      encerrada = true;
      break;
    }
  }
  return { conversationId, turnos, encerrada };
}

// Rascunho do chamado montado pelo código (sem gastar tokens): o último rascunho do modelo, se houver,
// mais a conversa inteira anexada, para o N1 ver o que já foi perguntado e respondido.
function rascunhoDoChamado(turnos: Turno[]) {
  const doModelo = turnos.findLast((t) => t.ticketDraft)?.ticketDraft;
  const conversa = turnos.map((t, i) => `${i + 1}. Usuário: ${t.pergunta}\n   Assistente: ${t.resposta}`).join("\n");
  return {
    title: doModelo?.title ?? "Dúvida não resolvida pelo assistente",
    description: `${doModelo?.description ?? "O assistente não conseguiu responder."}\n\nConversa com o assistente:\n${conversa}`,
    maintenanceId: doModelo?.maintenanceId ?? null,
  };
}

// ---------- Relatório ----------

const n = (x: number) => x.toLocaleString("pt-BR");
const usd = (x: number) => `US$ ${x.toFixed(5)}`;
const totalEntrada = (u: Uso) => u.entrada + u.cacheLeitura + u.cacheGravacao;
const soma = (ts: Turno[], f: (t: Turno) => number) => ts.reduce((a, t) => a + f(t), 0);

function tabelaTurnos(ts: Turno[]) {
  const linhas = ts.map(
    (t, i) =>
      `| ${i + 1} | ${t.mensagensEnviadas} | ${n(totalEntrada(t.uso))} | ${n(t.uso.entrada)} | ${n(t.uso.cacheLeitura)} | ${n(t.uso.cacheGravacao)} | ${n(t.uso.saida)} | ${usd(t.us)} |`,
  );
  return [
    "| Pergunta | Mensagens enviadas | Entrada total | Sem cache | Lido do cache | Gravado no cache | Saída | Custo |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ...linhas,
    `| **Total** | | **${n(soma(ts, (t) => totalEntrada(t.uso)))}** | ${n(soma(ts, (t) => t.uso.entrada))} | ${n(soma(ts, (t) => t.uso.cacheLeitura))} | ${n(soma(ts, (t) => t.uso.cacheGravacao))} | ${n(soma(ts, (t) => t.uso.saida))} | **${usd(soma(ts, (t) => t.us))}** |`,
  ].join("\n");
}

function salvar(prefixo: string, conteudo: string) {
  mkdirSync("resultados", { recursive: true });
  const arquivo = `resultados/${prefixo}-${new Date().toISOString().slice(0, 16).replace(/[T:]/g, "-")}.md`;
  writeFileSync(arquivo, conteudo);
  return arquivo;
}

// ---------- Modo comparativo ----------

const CONVERSA = [
  "não consigo cancelar o card",
  "e se o card já tiver pró-rata?",
  "onde eu vejo a pró-rata?",
  "deu produto bloqueado pra filial quando fui gerar o PC",
  "quem libera isso?",
  "o km ta errado e nao deixa fechar a os",
  "o que eu coloco no chamado?",
  "a os ja foi finalizada e preciso incluir um item",
  "quem reabre?",
  "não consigo excluir o insumo da manutenção",
  "e se for SA?",
  "obrigado, era isso",
];

async function comparar() {
  const resultados: { e: Estrategia; turnos: Turno[] }[] = [];
  for (const e of ESTRATEGIAS) {
    process.stdout.write(`${e.nome}: `);
    const { turnos } = await conversar(CONVERSA, e, { aoResponder: () => process.stdout.write(".") });
    resultados.push({ e, turnos });
    console.log(` ${usd(soma(turnos, (t) => t.us))}`);
  }

  const base = soma(resultados[0].turnos, (t) => t.us);
  const resumo = resultados.map(({ e, turnos }) => {
    const total = soma(turnos, (t) => t.us);
    const ultima = turnos.at(-1)!;
    const economia = base ? Math.round((1 - total / base) * 100) : 0;
    const mes = total * 200 * 22; // 200 conversas por dia, 22 dias úteis
    return `| ${e.nome} | ${n(soma(turnos, (t) => totalEntrada(t.uso)))} | ${n(totalEntrada(ultima.uso))} | ${usd(total)} | ${economia}% | US$ ${mes.toFixed(2)} |`;
  });

  const md = [
    `# Comparativo de prompt caching: conversa de ${CONVERSA.length} perguntas`,
    "",
    `Modelo: ${MODELO}. Data: ${new Date().toLocaleString("pt-BR")}. A mesma conversa foi enviada em cada estratégia.`,
    "",
    "## Resumo",
    "",
    "| Estratégia | Tokens de entrada (conversa) | Entrada da última pergunta | Custo da conversa | Economia x sem cache | Projeção: 200 conversas/dia, 22 dias |",
    "| --- | --- | --- | --- | --- | --- |",
    ...resumo,
    "",
    "Entrada total = tokens sem cache + lidos do cache + gravados no cache. Ler do cache custa ~10% da entrada normal; gravar custa ~125%.",
    "",
    ...resultados.flatMap(({ e, turnos }) => [`## ${e.nome}`, "", tabelaTurnos(turnos), ""]),
    "## Conversa usada",
    "",
    ...CONVERSA.map((p, i) => `${i + 1}. ${p}`),
    "",
  ].join("\n");
  console.log(`\nRelatório: ${salvar("cache", md)}`);
}

// ---------- Modo interativo ----------

async function interativo() {
  const e = ESTRATEGIAS[Number(process.env.ESTRATEGIA ?? 3) - 1] ?? ESTRATEGIAS[2];
  console.log(`Estratégia: ${e.nome} | modelo: ${MODELO}. Linha vazia ou "sair" encerra.\n`);
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

  // Lê linha a linha: funciona digitando e com entrada por pipe (printf '...' | npm run chat)
  async function* perguntas() {
    let fechado = false; // com pipe, a entrada acaba (e o readline fecha) antes das respostas chegarem
    rl.on("close", () => (fechado = true));
    rl.setPrompt("você> ");
    rl.prompt();
    for await (const linha of rl) {
      const p = linha.trim();
      if (!p || p === "sair") return;
      if (fechado) console.log(`você> ${p}`);
      yield p;
      if (!fechado) rl.prompt();
    }
  }

  let acumulado = 0;
  const { conversationId, turnos, encerrada } = await conversar(perguntas(), e, {
    gravar: true,
    encerrarAposFalhas: true,
    aoResponder: (t) => {
      acumulado += t.us;
      console.log(`bot> ${t.resposta}`);
      if (t.ticketDraft) console.log(`     [botão "Abrir chamado"]`);
      console.log(
        `     entrada ${n(totalEntrada(t.uso))} (cache lido ${n(t.uso.cacheLeitura)}, gravado ${n(t.uso.cacheGravacao)}) | saída ${n(t.uso.saida)} | ${usd(t.us)} | acumulado ${usd(acumulado)}\n`,
      );
    },
  });
  rl.close();
  if (!turnos.length) return;

  if (encerrada) {
    console.log(`bot> Não consegui ajudar nas últimas ${LIMITE_SEM_RESPOSTA} perguntas. Abra um chamado: a conversa vai anexada.`);
  }
  if (encerrada || turnos.some((t) => t.ticketDraft)) {
    const c = rascunhoDoChamado(turnos);
    console.log(`\n--- Rascunho do chamado (o usuário revisa e anexa o print antes de enviar) ---\n${c.title}\n\n${c.description}\n`);
  }
  console.log(`Conversa ${conversationId} gravada em resultados/conversas.jsonl`);

  const md = [
    `# Chat: ${e.nome}`,
    "",
    `Modelo: ${MODELO}. Data: ${new Date().toLocaleString("pt-BR")}.`,
    "",
    tabelaTurnos(turnos),
    "",
    "## Conversa",
    "",
    ...turnos.flatMap((t, i) => [`**${i + 1}. ${t.pergunta}**`, "", t.resposta, ""]),
  ].join("\n");
  console.log(`Relatório: ${salvar("chat", md)}`);
}

await (process.argv.includes("--comparar") ? comparar() : interativo());
