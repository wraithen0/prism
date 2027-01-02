#define _GNU_SOURCE
#include "prism/prism.h"

#include <dlfcn.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define PRISM_MAX_SERVICES  64
#define PRISM_MAX_PLUGINS   128
#define PRISM_MAX_LISTENERS 64

typedef struct { char *name; prism_service svc; } svc_t;
typedef struct { char *topic; prism_event_fn fn; void *ud; } listener_t;
typedef struct { prism_plugin *desc; void *dl; } plug_t;

struct prism_runtime {
    prism_config cfg;
    prism_host host;
    svc_t services[PRISM_MAX_SERVICES];
    int n_services;
    listener_t listeners[PRISM_MAX_LISTENERS];
    int n_listeners;
    plug_t plugins[PRISM_MAX_PLUGINS];
    int n_plugins, n_initialized;
};

void prism_cfg_set(prism_config *c, const char *key, const char *val) {
    for (size_t i = 0; i < c->n; i++) {
        if (strcmp(c->items[i].key, key) == 0) {
            char *v = strdup(val);
            if (!v) {
                fprintf(stderr, "prism: cfg: out of memory, keeping old '%s'\n", key);
                return;
            }
            free(c->items[i].val);
            c->items[i].val = v;
            return;
        }
    }

    char *k = strdup(key);
    char *v = k ? strdup(val) : NULL;
    if (!k || !v) {
        free(k); free(v);
        fprintf(stderr, "prism: cfg: out of memory, ignoring '%s'\n", key);
        return;
    }
    if (c->n == c->cap) {
        size_t ncap = c->cap ? c->cap * 2 : 16;
        prism_kv *ni = realloc(c->items, ncap * sizeof *ni);
        if (!ni) {
            free(k); free(v);
            fprintf(stderr, "prism: cfg: out of memory, ignoring '%s'\n", key);
            return;
        }
        c->items = ni;
        c->cap = ncap;
    }
    c->items[c->n].key = k;
    c->items[c->n].val = v;
    c->n++;
}

const char *prism_cfg_get(const prism_config *c, const char *key, const char *def) {
    if (c)
        for (size_t i = 0; i < c->n; i++)
            if (strcmp(c->items[i].key, key) == 0) return c->items[i].val;
    return def;
}

long prism_cfg_int(const prism_config *c, const char *key, long def) {
    const char *v = prism_cfg_get(c, key, NULL);
    if (!v || !*v) return def;

    char *endptr = NULL;
    errno = 0;
    long val = strtol(v, &endptr, 10);

    if (endptr == v) return def;
    if (errno == ERANGE) return def;

    if (*endptr != '\0') return def;

    return val;
}

double prism_cfg_num(const prism_config *c, const char *key, double def) {
    const char *v = prism_cfg_get(c, key, NULL);
    if (!v || !*v) return def;

    char *endptr = NULL;
    errno = 0;
    double val = strtod(v, &endptr);

    if (endptr == v) return def;
    if (errno == ERANGE) return def;
    if (*endptr != '\0') return def;

    return val;
}

void prism_cfg_free(prism_config *c) {
    for (size_t i = 0; i < c->n; i++) { free(c->items[i].key); free(c->items[i].val); }
    free(c->items);
    c->items = NULL; c->n = c->cap = 0;
}

static void cfg_load_file(prism_config *c, const char *path);

prism_config *prism_config_new(void) {
    prism_config *c = calloc(1, sizeof *c);
    return c;
}

void prism_config_load_file(prism_config *c, const char *path) { cfg_load_file(c, path); }

static char *trim(char *s) {
    while (*s == ' ' || *s == '\t') s++;
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' || s[n - 1] == '\n')) s[--n] = 0;
    return s;
}

static void cfg_load_file(prism_config *c, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "prism: cannot open config %s: %s\n", path, strerror(errno)); return; }
    char *line = NULL; size_t cap = 0; ssize_t len;
    while ((len = getline(&line, &cap, f)) != -1) {
        char *s = trim(line);
        if (!*s || *s == '#') continue;
        char *eq = strchr(s, '=');
        if (!eq) { fprintf(stderr, "prism: config %s: ignoring malformed line: %s\n", path, s); continue; }
        *eq = 0;
        prism_cfg_set(c, trim(s), trim(eq + 1));
    }
    free(line);
    fclose(f);
}

static void cfg_load_argv(prism_config *c, int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        char *a = argv[i];
        if (a[0] == '-' && a[1] == '-') {
            char *k = a + 2;
            if (strcmp(k, "list") == 0) { prism_cfg_set(c, "run.list", "1"); continue; }
            char *eq = strchr(k, '=');
            if (eq) {
                *eq = 0;
                char key[128];
                snprintf(key, sizeof key, "%s", k);
                for (char *p = key; *p; p++) if (*p == '-') *p = '.';
                prism_cfg_set(c, key, eq + 1);
            } else if (i + 1 < argc) {
                char key[128];
                snprintf(key, sizeof key, "%s", k);
                for (char *p = key; *p; p++) if (*p == '-') *p = '.';
                prism_cfg_set(c, key, argv[++i]);
            }
        } else if (a[0] != '-' && i > 0) {
            prism_cfg_set(c, "run.prompt", a);
        }
    }
}

static void cfg_defaults(prism_config *c) {
    static const struct { const char *k, *v; } D[] = {
        { "plugins.path",        "build/plugins"   },
        { "boot.plugins",        "*"               },
        { "log.level",           "info"            },
        { "kernels.threads",     "0"               },
        { "model.active",        "model.llama2c"   },
        { "tokenizer.active",    "tok.byte"        },
        { "sampler.active",      "sampler.basic"   },
        { "sampler.temperature", "1.0"             },
        { "sampler.top_k",       "0"               },
        { "sampler.top_p",       "1.0"             },
        { "sampler.seed",        "0"               },
        { "loop.active",         "loop.generate"   },
        { "generate.max_new",    "256"             },
        { "generate.bos",        "-1"              },
        { "io.active",           "io.cli"          },
        { NULL, NULL },
    };
    for (int i = 0; D[i].k; i++) prism_cfg_set(c, D[i].k, D[i].v);
}

static int level_from_cfg(const prism_config *c) {
    const char *l = prism_cfg_get(c, "log.level", "info");
    if (!strcmp(l, "debug")) return PRISM_LOG_DEBUG;
    if (!strcmp(l, "warn")) return PRISM_LOG_WARN;
    if (!strcmp(l, "error")) return PRISM_LOG_ERROR;
    return PRISM_LOG_INFO;
}

static void host_log(prism_host *h, int level, const char *fmt, ...) {
    prism_runtime *rt = h->ud;
    if (level < level_from_cfg(&rt->cfg)) return;
    static const char *tag[] = { "DEBUG", "INFO", "WARN", "ERROR" };
    fputs("[prism:", stderr);
    fputs(level >= 0 && level <= 3 ? tag[level] : "?", stderr);
    fputs("] ", stderr);
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
    fputc('\n', stderr);
}

static const char *host_cfg(prism_host *h, const char *key, const char *def) {
    return prism_cfg_get(&((prism_runtime *)h->ud)->cfg, key, def);
}

static long host_cfg_int(prism_host *h, const char *key, long def) {
    return prism_cfg_int(&((prism_runtime *)h->ud)->cfg, key, def);
}

static double host_cfg_num(prism_host *h, const char *key, double def) {
    return prism_cfg_num(&((prism_runtime *)h->ud)->cfg, key, def);
}

static int host_provide(prism_host *h, const char *service, const void *iface, void *state) {
    prism_runtime *rt = h->ud;
    for (int i = 0; i < rt->n_services; i++) {
        if (strcmp(rt->services[i].name, service) == 0) {
            host_log(h, PRISM_LOG_WARN, "service '%s' replaced", service);
            rt->services[i].svc.iface = iface;
            rt->services[i].svc.state = state;
            return 0;
        }
    }
    if (rt->n_services >= PRISM_MAX_SERVICES) {
        host_log(h, PRISM_LOG_ERROR, "service table full, cannot provide '%s'", service);
        return -1;
    }
    char *name = strdup(service);
    if (!name) {
        host_log(h, PRISM_LOG_ERROR, "out of memory providing service '%s'", service);
        return -1;
    }
    rt->services[rt->n_services].name = name;
    rt->services[rt->n_services].svc.iface = iface;
    rt->services[rt->n_services].svc.state = state;
    rt->n_services++;
    return 0;
}

static prism_service *host_require(prism_host *h, const char *service) {
    prism_runtime *rt = h->ud;
    int optional = service[0] == '?';
    if (optional) service++;
    for (int i = 0; i < rt->n_services; i++)
        if (strcmp(rt->services[i].name, service) == 0) return &rt->services[i].svc;
    if (!optional) host_log(h, PRISM_LOG_ERROR, "required service '%s' is not provided by any plugin", service);
    return NULL;
}

static int topic_match(const char *pat, const char *topic) {
    size_t n = strlen(pat);
    if (n && pat[n - 1] == '*') return strncmp(pat, topic, n - 1) == 0;
    return strcmp(pat, topic) == 0;
}

static int host_on(prism_host *h, const char *topic, prism_event_fn fn, void *ud) {
    prism_runtime *rt = h->ud;
    if (rt->n_listeners >= PRISM_MAX_LISTENERS) return -1;
    char *t = strdup(topic);
    if (!t) return -1;
    rt->listeners[rt->n_listeners].topic = t;
    rt->listeners[rt->n_listeners].fn = fn;
    rt->listeners[rt->n_listeners].ud = ud;
    rt->n_listeners++;
    return 0;
}

static void host_emit(prism_host *h, const char *topic, void *data) {
    prism_runtime *rt = h->ud;
    prism_event ev = { topic, data };
    for (int i = 0; i < rt->n_listeners; i++)
        if (topic_match(rt->listeners[i].topic, topic))
            rt->listeners[i].fn(rt->listeners[i].ud, &ev);
}

static long host_now_ms(prism_host *h) {
    (void)h;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void slugify(const char *in, char *out, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; in[i] && j + 1 < cap; i++) {
        char ch = in[i];
        if (ch == '.' || ch == '-') ch = '_';
        out[j++] = ch;
    }
    out[j] = 0;
}

static int load_one(prism_runtime *rt, const char *file, const char *want_name) {
    if (rt->n_plugins >= PRISM_MAX_PLUGINS) return -1;

    void *dl = dlopen(file, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!dl) {
        host_log(&rt->host, PRISM_LOG_WARN, "dlopen %s failed: %s", file, dlerror());
        return -1;
    }
    const char *base = strrchr(file, '/');
    base = base ? base + 1 : file;
    char slug[128];
    if (strncmp(base, "libprism_", 9) == 0) snprintf(slug, sizeof slug, "%s", base + 9);
    else snprintf(slug, sizeof slug, "%s", base);
    char *dot = strstr(slug, ".so");
    if (dot) *dot = 0;

    char sym[160];
    snprintf(sym, sizeof sym, "prism_plugin__%s", slug);
    prism_plugin_entry entry = (prism_plugin_entry)dlsym(dl, sym);
    if (!entry) entry = (prism_plugin_entry)dlsym(dl, "prism_plugin");
    if (!entry) {
        host_log(&rt->host, PRISM_LOG_ERROR, "%s: no prism_plugin__%s() entry point", file, slug);
        dlclose(dl);
        return -1;
    }
    prism_plugin *d = (prism_plugin *)entry();
    if (!d || d->abi != PRISM_ABI || !d->name || !d->init || !d->start) {
        host_log(&rt->host, PRISM_LOG_ERROR, "%s: bad plugin descriptor (abi mismatch?)", file);
        dlclose(dl);
        return -1;
    }
    if (want_name && strcmp(d->name, want_name) != 0) {
        dlclose(dl);
        return 1;
    }
    for (int i = 0; i < rt->n_plugins; i++) {
        if (strcmp(rt->plugins[i].desc->name, d->name) == 0) {
            host_log(&rt->host, PRISM_LOG_WARN, "plugin '%s' loaded twice, ignoring %s", d->name, file);
            dlclose(dl);
            return 1;
        }
    }
    rt->plugins[rt->n_plugins].desc = d;
    rt->plugins[rt->n_plugins].dl = dl;
    rt->n_plugins++;
    return 0;
}

#define PRISM_MAX_PLUGIN_DIRS 8
static int split_plugin_dirs(char *pbuf, char **dirs) {
    int n = 0;
    char *save = NULL;
    for (char *p = strtok_r(pbuf, ":", &save); p; p = strtok_r(NULL, ":", &save)) {
        if (n == PRISM_MAX_PLUGIN_DIRS - 1) {
            break;
        }
        p = trim(p);
        if (*p) dirs[n++] = p;
    }
    dirs[n] = NULL;
    return n;
}

static int discover_plugins(prism_runtime *rt) {
    const char *paths = prism_cfg_get(&rt->cfg, "plugins.path", "build/plugins");
    const char *list = prism_cfg_get(&rt->cfg, "boot.plugins", "*");

    char pbuf[1024];
    snprintf(pbuf, sizeof pbuf, "%s", paths);
    char *dirs[PRISM_MAX_PLUGIN_DIRS];
    int ndirs = split_plugin_dirs(pbuf, dirs);

    if (strcmp(list, "*") == 0) {

        for (int di = 0; di < ndirs; di++) {
            DIR *d = opendir(dirs[di]);
            if (!d) {
                host_log(&rt->host, PRISM_LOG_WARN,
                         "plugin dir '%s' not found (build first: make)", dirs[di]);
                continue;
            }
            struct dirent *e;
            while ((e = readdir(d))) {
                size_t n = strlen(e->d_name);
                if (n > 4 && strcmp(e->d_name + n - 3, ".so") == 0) {
                    char file[1200];
                    snprintf(file, sizeof file, "%s/%s", dirs[di], e->d_name);
                    load_one(rt, file, NULL);
                }
            }
            closedir(d);
        }
        if (rt->n_plugins == 0) {
            host_log(&rt->host, PRISM_LOG_ERROR, "no plugins found in '%s'", paths);
            return -1;
        }
    } else {
        char lbuf[1024], *lsave = NULL;
        snprintf(lbuf, sizeof lbuf, "%s", list);
        for (char *nm = strtok_r(lbuf, ",", &lsave); nm; nm = strtok_r(NULL, ",", &lsave)) {
            nm = trim(nm);
            char slug[128];
            slugify(nm, slug, sizeof slug);
            int found = 0;

            for (int di = 0; di < ndirs && !found; di++) {
                char file[1200];
                snprintf(file, sizeof file, "%s/libprism_%s.so", dirs[di], slug);
                struct stat st;
                if (stat(file, &st) == 0) {
                    if (load_one(rt, file, nm) == 0) found = 1;
                    break;
                }
            }
            if (!found) {
                host_log(&rt->host, PRISM_LOG_ERROR, "plugin '%s' not found (searched %s)", nm, paths);
                return -1;
            }
        }
    }

    for (int i = 1; i < rt->n_plugins; i++) {
        plug_t key = rt->plugins[i];
        int j = i - 1;
        while (j >= 0) {
            prism_plugin *a = rt->plugins[j].desc, *b = key.desc;
            if (a->layer < b->layer || (a->layer == b->layer && a->priority <= b->priority)) break;
            rt->plugins[j + 1] = rt->plugins[j];
            j--;
        }
        rt->plugins[j + 1] = key;
    }
    return 0;
}

static int check_requires(prism_runtime *rt) {
    for (int i = 0; i < rt->n_plugins; i++) {
        prism_plugin *d = rt->plugins[i].desc;
        if (!d->requires) continue;
        char buf[512];
        snprintf(buf, sizeof buf, "%s", d->requires);
        for (char *r = strtok(buf, ","); r; r = strtok(NULL, ",")) {
            r = trim(r);
            int ok = 0;
            for (int s = 0; s < rt->n_services; s++)
                if (strcmp(rt->services[s].name, r) == 0) { ok = 1; break; }
            if (!ok) {
                host_log(&rt->host, PRISM_LOG_ERROR,
                         "plugin '%s' requires service '%s' which no plugin provides", d->name, r);
                return -1;
            }
        }
    }
    return 0;
}

static void free_runtime(prism_runtime *rt) {
    if (!rt) return;
    prism_cfg_free(&rt->cfg);
    for (int i = 0; i < rt->n_services; i++) free(rt->services[i].name);
    for (int i = 0; i < rt->n_listeners; i++) free(rt->listeners[i].topic);
    for (int i = 0; i < rt->n_plugins; i++)
        if (rt->plugins[i].dl) dlclose(rt->plugins[i].dl);
    free(rt);
}

prism_runtime *prism_boot_ex(int argc, char **argv, unsigned flags) {
    return prism_boot_with_config(argc, argv, flags, NULL);
}

prism_runtime *prism_boot_with_config(int argc, char **argv, unsigned flags,
                                      const prism_config *extra) {
    prism_runtime *rt = calloc(1, sizeof *rt);
    if (!rt) return NULL;
    rt->host.host_abi = PRISM_ABI;
    rt->host.ud = rt;
    rt->host.log = host_log;
    rt->host.cfg = host_cfg;
    rt->host.cfg_int = host_cfg_int;
    rt->host.cfg_num = host_cfg_num;
    rt->host.provide = host_provide;
    rt->host.require = host_require;
    rt->host.on = host_on;
    rt->host.emit = host_emit;
    rt->host.now_ms = host_now_ms;

    cfg_defaults(&rt->cfg);

    for (int i = 1; i < argc - 1; i++)
        if (strcmp(argv[i], "--config") == 0) { cfg_load_file(&rt->cfg, argv[i + 1]); break; }
    if (!prism_cfg_get(&rt->cfg, "config", NULL)) {
        struct stat st;
        if (stat("prism.conf", &st) == 0) cfg_load_file(&rt->cfg, "prism.conf");
    }
    if (extra)
        for (size_t i = 0; i < extra->n; i++)
            prism_cfg_set(&rt->cfg, extra->items[i].key, extra->items[i].val);
    cfg_load_argv(&rt->cfg, argc, argv);
    if (!prism_cfg_get(&rt->cfg, "kernels.active", NULL)) {
        const char *model = prism_cfg_get(&rt->cfg, "model.active", "");
        prism_cfg_set(&rt->cfg, "kernels.active", !strcmp(model, "model.llama2c") ? "kernel.auto" : "kernel.ref");
    }

    if (discover_plugins(rt) != 0) { free_runtime(rt); return NULL; }

    for (int i = 0; i < rt->n_plugins; i++) {
        plug_t *p = &rt->plugins[i];
        host_log(&rt->host, PRISM_LOG_DEBUG, "init %s (layer %d)", p->desc->name, p->desc->layer);
        if (p->desc->init(p->desc, &rt->host) != 0) {
            host_log(&rt->host, PRISM_LOG_ERROR, "plugin '%s' failed to init", p->desc->name);
            prism_shutdown(rt);
            return NULL;
        }
        rt->n_initialized++;
    }

    if (!(flags & PRISM_BOOT_NO_START)) {
        if (check_requires(rt) != 0) { prism_shutdown(rt); return NULL; }
        for (int i = 0; i < rt->n_plugins; i++) {
            plug_t *p = &rt->plugins[i];
            host_log(&rt->host, PRISM_LOG_DEBUG, "start %s", p->desc->name);
            if (p->desc->start(p->desc) != 0) {
                host_log(&rt->host, PRISM_LOG_ERROR, "plugin '%s' failed to start", p->desc->name);
                prism_shutdown(rt);
                return NULL;
            }
        }
    }
    return rt;
}

prism_runtime *prism_boot(int argc, char **argv) { return prism_boot_ex(argc, argv, 0); }

void prism_shutdown(prism_runtime *rt) {
    if (!rt) return;
    for (int i = rt->n_initialized - 1; i >= 0; i--) {
        plug_t *p = &rt->plugins[i];
        if (p->desc->stop) {
            host_log(&rt->host, PRISM_LOG_DEBUG, "stop %s", p->desc->name);
            p->desc->stop(p->desc);
        }
    }
    free_runtime(rt);
}

prism_host *prism_runtime_host(prism_runtime *rt) { return rt ? &rt->host : NULL; }

void prism_runtime_dump(prism_runtime *rt, FILE *out) {
    static const struct { int id; const char *name; } L[] = {
        { PRISM_LAYER_PLATFORM, "PLATFORM" }, { PRISM_LAYER_KERNEL, "KERNEL" },
        { PRISM_LAYER_TOKENIZER, "TOKENIZER" }, { PRISM_LAYER_MODEL, "MODEL" },
        { PRISM_LAYER_SAMPLER, "SAMPLER" }, { PRISM_LAYER_LOOP, "LOOP" },
        { PRISM_LAYER_IO, "IO" },
    };
    fprintf(out, "prism runtime — %d plugin(s), %d service(s)\n", rt->n_plugins, rt->n_services);
    for (int i = 0; i < rt->n_plugins; i++) {
        prism_plugin *d = rt->plugins[i].desc;
        const char *ln = "?";
        for (size_t k = 0; k < sizeof L / sizeof L[0]; k++)
            if (L[k].id == d->layer) ln = L[k].name;
        fprintf(out, "  [%-9s] %-16s v%s prio=%d%s%s\n", ln, d->name, d->version ? d->version : "?",
                d->priority, d->requires ? " requires " : "", d->requires ? d->requires : "");
    }
    fprintf(out, "services:");
    for (int i = 0; i < rt->n_services; i++) fprintf(out, " %s", rt->services[i].name);
    fprintf(out, "\nconfig:\n");
    for (size_t i = 0; i < rt->cfg.n; i++)
        fprintf(out, "  %-22s = %s\n", rt->cfg.items[i].key, rt->cfg.items[i].val);
}
