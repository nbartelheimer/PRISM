#include "prism.h"

#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <mpi.h>
#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_rma.h>
#include <rdma/fi_tagged.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef PRISM_HAVE_XPMEM
#include <stdatomic.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xpmem.h>
#endif

#define PRISM_ERROR -1
#define PRISM_SUCCESS 0

// #define DEBUG
#ifdef DEBUG
#define OPT_PERSISTENT_INFO(fmt, ...)                                  \
	fprintf(stdout, "[OPT PERSISTENT INFO] %s:%d:%s(): " fmt "\n", \
		__FILE__, __LINE__, __func__, ##__VA_ARGS__);          \
	fflush(stdout)
#else
#define OPT_PERSISTENT_INFO(fmt, ...)
#endif

#define OPT_PERSISTENT_ERR(fmt, ...)                                    \
	fprintf(stderr, "[OPT PERSISTENT ERROR] %s:%d:%s(): " fmt "\n", \
		__FILE__, __LINE__, __func__, ##__VA_ARGS__)

#define READY_TO_RECEIVE_FLAG 98
#define TRANSMISSION_COMPLETE_FLAG 99

#define PERSISTENT_LIKELY(x) __builtin_expect(!!(x), 1)
#define PERSISTENT_UNLIKELY(x) __builtin_expect(!!(x), 0)

#define PERSISTENT_ALWAYS_INLINE __attribute__((always_inline))

#define MPIEXT_PERSISTENT_DEFAULT_COMP 64
#define DEFAULT_REQUEST_STORE_SIZE UINT32_C(512)
#define PERSISTENT_EAGER_MAX 4096

static size_t persistent_eager_max = PERSISTENT_EAGER_MAX;

/* Setup remains on the application's MPI channel. All peers use this format. */
#define PERSISTENT_SETUP_WORDS 11
#define PERSISTENT_SETUP_MAGIC UINT64_C(0x5052534953540004)

/* Fit within verbs' 32-bit remote CQ data. Low nine bits address 512 requests.
 */
#define PERSISTENT_CQ_INDEX_MASK (DEFAULT_REQUEST_STORE_SIZE - 1)
#define PERSISTENT_CQ_SLOT UINT32_C(512)
#define PERSISTENT_CQ_CREDIT UINT32_C(1024)

typedef enum mpiext_persistent_request_init_state {
	CHECK_FOR_REMOTE_INFO = 1,
	READY
} mpiext_persistent_request_init_state_t;

typedef enum mpiext_persistent_op_type {
	PERSISTENT_SEND = 1,
	PERSISTENT_RECV,
	OP_INVALID
} mpiext_persistent_op_type_t;

typedef enum request_store_state {
	REQ_ACTIVE = 1,
	REQ_FREE
} request_store_state_t;

typedef struct persistent_setup_record {
	uint64_t words[PERSISTENT_SETUP_WORDS];
	struct persistent_setup_record *next;
} persistent_setup_record_t;

typedef struct persistent_setup_block {
	persistent_setup_record_t records[DEFAULT_REQUEST_STORE_SIZE];
	struct persistent_setup_block *next;
} persistent_setup_block_t;

typedef struct persistent_setup_stream {
	MPI_Comm comm;
	int peer_rank;
	int tag;
	uint64_t
	    next_sequence[2]; /* Local SEND and RECV initialization order. */
	persistent_setup_record_t *pending;
	struct persistent_setup_stream *next;
} persistent_setup_stream_t;

#ifdef PRISM_HAVE_XPMEM
enum { XPMEM_IDLE, XPMEM_READY, XPMEM_COMPLETE, XPMEM_FAILED };
enum { HYBRID_SEND_READY = 1, HYBRID_RECV_READY = 2, HYBRID_NEXT = 4 };
#define HYBRID_BOTH_READY (HYBRID_SEND_READY | HYBRID_RECV_READY)

/* A sender's slot receives RTR. A receiver's slot receives completion.
 * Keep signals for adjacent requests on separate cache lines. */
typedef struct prism_xpmem_signal {
	_Alignas(64) atomic_int value;
	atomic_ullong hybrid_ready;
	atomic_ullong hybrid_completed;
} prism_xpmem_signal_t;

typedef struct prism_xpmem_mapping {
	void *address;
	xpmem_apid_t apid;
} prism_xpmem_mapping_t;
#endif

typedef struct mpiext_persistent_ctx {
	struct fi_info *fi;
	struct fid_fabric *fabric;
	struct fid_domain *domain;
	struct fid_cq *cq;
	struct fid_av *av;
	struct fid_ep *ep;
	fi_addr_t *peer_addr;
	int n_peers;
	int my_world_rank;
	int error;
#ifdef PRISM_HAVE_XPMEM
	prism_xpmem_signal_t *xpmem_control;
	xpmem_segid_t xpmem_control_id;
	prism_xpmem_mapping_t *xpmem_peers;
	size_t page_size;
	size_t control_size;
	unsigned fabric_requests;
	bool xpmem_hybrid;
	struct persistent_request *hybrid_pending;
#endif
} mpiext_persistent_ctx_t;

typedef struct persistent_request {
	uint64_t remote_data_addr;
	uint64_t remote_flag_addr;
	uint64_t remote_data_mkey;
	uint64_t remote_flag_mkey;
	uint64_t posted_ops;
	uint64_t completed_ops;
	size_t size;
	size_t my_rdma_info_size;
	struct fid_mr *data_buffer_mr;
	struct fid_mr *flag_buffer_mr;
	void *data_buffer;
	void *my_rdma_info_buffer;
	uint32_t remote_store_index;
	int flag_buffer;
	int tag;
	int peer_rank;
	int store_index;
	MPI_Comm req_comm;
	mpiext_persistent_request_init_state_t init_state;
	mpiext_persistent_op_type_t op_type;
	request_store_state_t req_state;
	int error;
	fi_addr_t peer_addr;
	bool use_xpmem;
#ifdef PRISM_HAVE_XPMEM
	prism_xpmem_signal_t *xpmem_remote_signal;
	prism_xpmem_signal_t *xpmem_local_signal;
	xpmem_segid_t xpmem_data_id;
	prism_xpmem_mapping_t xpmem_data;
	void *xpmem_remote_buffer;
	size_t xpmem_data_offset;
	bool xpmem_active;
	bool hybrid_active;
	unsigned long long hybrid_generation;
	struct persistent_request *hybrid_next;
#endif
	persistent_setup_stream_t *setup_stream;
	uint64_t setup_sequence;
	bool buffered;
	bool buffered_active;
	bool slot_available[2];
	bool slot_ready[2];
	void *bounce_buffer;
	size_t remote_size;
	uint64_t buffered_sent;
	uint64_t buffered_consumed;
} persistent_request_t;

typedef struct request_element {
	uint32_t index;
	struct request_element *next;
} request_element_t;

static mpiext_persistent_ctx_t ctx;

static persistent_request_t *request_store = NULL;
static request_element_t *free_requests_head = NULL;
static request_element_t *free_requests_tail = NULL;
static request_element_t *request_element_mpool = NULL;
static persistent_setup_stream_t *setup_streams = NULL;
static persistent_setup_block_t *setup_blocks = NULL;
static persistent_setup_record_t *free_setup_records = NULL;

#ifdef PRISM_HAVE_XPMEM
static bool mpiext_persistent_xpmem_attach(prism_xpmem_mapping_t *mapping,
					  xpmem_segid_t segment, size_t size) {
	if (segment == -1) return false;
	xpmem_apid_t apid = xpmem_get(segment, XPMEM_RDWR, XPMEM_PERMIT_MODE, NULL);
	if (apid == -1) return false;
	struct xpmem_addr addr = {.apid = apid, .offset = 0};
	void *address = xpmem_attach(addr, size, NULL);
	if (address == (void *)-1) {
		xpmem_release(apid);
		return false;
	}
	mapping->address = address;
	mapping->apid = apid;
	return true;
}

static void mpiext_persistent_xpmem_detach(prism_xpmem_mapping_t *mapping) {
	if (!mapping->address) return;
	xpmem_detach(mapping->address);
	xpmem_release(mapping->apid);
	mapping->address = NULL;
}

static void mpiext_persistent_xpmem_finalize(void) {
	if (ctx.xpmem_peers) {
		for (int i = 0; i < ctx.n_peers; ++i)
			mpiext_persistent_xpmem_detach(&ctx.xpmem_peers[i]);
		free(ctx.xpmem_peers);
		ctx.xpmem_peers = NULL;
	}
	if (ctx.xpmem_control) {
		if (ctx.xpmem_control_id != -1) xpmem_remove(ctx.xpmem_control_id);
		munmap(ctx.xpmem_control, ctx.control_size);
		ctx.xpmem_control = NULL;
	}
}

static int mpiext_persistent_xpmem_init(void) {
	MPI_Comm local;
	int ret = PMPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
	                               ctx.my_world_rank, MPI_INFO_NULL, &local);
	if (ret != MPI_SUCCESS) return ret;
	int local_size;
	PMPI_Comm_size(local, &local_size);
	if (local_size < 2) return PMPI_Comm_free(&local);

	const char *enabled = getenv("PRISM_IB_XPMEM");
	int usable = ATOMIC_INT_LOCK_FREE == 2 && (!enabled || strcmp(enabled, "0"));
	long page_size = sysconf(_SC_PAGESIZE);
	usable = usable && page_size > 0;
	int all_usable;
	ret = PMPI_Allreduce(&usable, &all_usable, 1, MPI_INT, MPI_MIN, local);
	if (ret != MPI_SUCCESS || !all_usable) goto out;

	ctx.page_size = (size_t)page_size;
	size_t bytes = DEFAULT_REQUEST_STORE_SIZE * sizeof(*ctx.xpmem_control);
	ctx.control_size = ((bytes - 1) / ctx.page_size + 1) * ctx.page_size;
	ctx.xpmem_control_id = -1;
	void *control = mmap(NULL, ctx.control_size, PROT_READ | PROT_WRITE,
	                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (control != MAP_FAILED) {
		ctx.xpmem_control = control;
		for (uint32_t i = 0; i < DEFAULT_REQUEST_STORE_SIZE; ++i) {
			atomic_init(&ctx.xpmem_control[i].value, XPMEM_IDLE);
			atomic_init(&ctx.xpmem_control[i].hybrid_ready, 0);
			atomic_init(&ctx.xpmem_control[i].hybrid_completed, 0);
		}
		ctx.xpmem_control_id = xpmem_make(control, ctx.control_size,
		                                  XPMEM_PERMIT_MODE, (void *)(uintptr_t)0600);
	}
	int64_t local_info[2] = {ctx.my_world_rank, ctx.xpmem_control_id};
	int64_t (*peer_info)[2] = calloc((size_t)local_size, sizeof(*peer_info));
	ctx.xpmem_peers = calloc((size_t)ctx.n_peers, sizeof(*ctx.xpmem_peers));
	usable = ctx.xpmem_control_id != -1 && peer_info && ctx.xpmem_peers;
	ret = PMPI_Allreduce(&usable, &all_usable, 1, MPI_INT, MPI_MIN, local);
	if (ret == MPI_SUCCESS && all_usable) {
		ret = PMPI_Allgather(local_info, 2, MPI_INT64_T, peer_info, 2,
		                     MPI_INT64_T, local);
		if (ret == MPI_SUCCESS) {
			for (int i = 0; i < local_size; ++i) {
				int world_peer = (int)peer_info[i][0];
				if (world_peer == ctx.my_world_rank) continue;
				if (!mpiext_persistent_xpmem_attach(&ctx.xpmem_peers[world_peer],
				                                    peer_info[i][1], ctx.control_size)) {
					usable = 0;
					break;
				}
			}
			ret = PMPI_Allreduce(&usable, &all_usable, 1, MPI_INT, MPI_MIN, local);
		}
	}
	free(peer_info);
	if (ret == MPI_SUCCESS && all_usable) {
		const char *protocol = getenv("PRISM_IB_XPMEM_PROTOCOL");
		int hybrid = ATOMIC_LLONG_LOCK_FREE == 2 && protocol &&
		             strcmp(protocol, "hybrid") == 0;
		int all_hybrid;
		ret = PMPI_Allreduce(&hybrid, &all_hybrid, 1, MPI_INT, MPI_MIN, local);
		ctx.xpmem_hybrid = ret == MPI_SUCCESS && all_hybrid;
	}
out:
	if (ret != MPI_SUCCESS || !all_usable) mpiext_persistent_xpmem_finalize();
	const char *verbose = getenv("PRISM_VERBOSE");
	if (verbose && strcmp(verbose, "1") == 0)
		fprintf(stderr, "PRISM IB rank %d: local rendezvous uses %s\n",
		        ctx.my_world_rank, ctx.xpmem_hybrid ? "XPMEM hybrid" :
		        ctx.xpmem_peers ? "XPMEM RTR" : "libfabric");
	int free_ret = PMPI_Comm_free(&local);
	return ret == MPI_SUCCESS ? free_ret : ret;
}

static bool mpiext_persistent_xpmem_span(size_t offset, size_t bytes,
					size_t *span) {
	if (offset >= ctx.page_size || bytes > SIZE_MAX - offset) return false;
	size_t end = offset + bytes;
	size_t padding = (ctx.page_size - end % ctx.page_size) % ctx.page_size;
	if (end > SIZE_MAX - padding) return false;
	*span = end + padding;
	return true;
}

static int mpiext_persistent_xpmem_export(persistent_request_t *request) {
	request->xpmem_local_signal = &ctx.xpmem_control[request->store_index];
	atomic_store_explicit(&request->xpmem_local_signal->value, XPMEM_IDLE,
	                      memory_order_relaxed);
	if (ctx.xpmem_hybrid) {
		atomic_store_explicit(&request->xpmem_local_signal->hybrid_ready, 0,
		                      memory_order_relaxed);
		atomic_store_explicit(&request->xpmem_local_signal->hybrid_completed, 0,
		                      memory_order_relaxed);
	}
	bool send = request->op_type == PERSISTENT_SEND;
	if ((send && !ctx.xpmem_hybrid) || !request->size) return PRISM_SUCCESS;
	uintptr_t addr = (uintptr_t)request->data_buffer;
	request->xpmem_data_offset = addr % ctx.page_size;
	uintptr_t base = addr - request->xpmem_data_offset;
	size_t span;
	if (!mpiext_persistent_xpmem_span(request->xpmem_data_offset, request->size, &span) ||
	    span > UINTPTR_MAX - base) return MPI_ERR_COUNT;
	request->xpmem_data_id = xpmem_make((void *)base, span, XPMEM_PERMIT_MODE,
	                                   (void *)(uintptr_t)0600);
	if (request->xpmem_data_id != -1) return PRISM_SUCCESS;
	OPT_PERSISTENT_ERR("XPMEM buffer export failed: %s", strerror(errno));
	return MPI_ERR_OTHER;
}
#endif

/* Independent of request storage: start with the same capacity and grow in
 * equally sized blocks if unmatched remote metadata exceeds that capacity. */
static int mpiext_persistent_grow_setup_pool(void) {
	persistent_setup_block_t *block = malloc(sizeof(*block));
	if (block == NULL) return MPI_ERR_NO_MEM;
	block->next = setup_blocks;
	setup_blocks = block;
	for (uint32_t i = 0; i < DEFAULT_REQUEST_STORE_SIZE; ++i) {
		block->records[i].next = free_setup_records;
		free_setup_records = &block->records[i];
	}
	return PRISM_SUCCESS;
}

static inline persistent_setup_record_t *mpiext_persistent_get_setup_record(
    void) {
	if (free_setup_records == NULL &&
	    mpiext_persistent_grow_setup_pool() != PRISM_SUCCESS)
		return NULL;
	persistent_setup_record_t *record = free_setup_records;
	free_setup_records = record->next;
	record->next = NULL;
	return record;
}

static inline void mpiext_persistent_put_setup_record(
    persistent_setup_record_t *record) {
	record->next = free_setup_records;
	free_setup_records = record;
}

static void mpiext_persistent_forget_setup(persistent_request_t *request) {
	if (request->setup_stream == NULL) return;
	uint64_t remote_type = request->op_type == PERSISTENT_SEND
				   ? PERSISTENT_RECV
				   : PERSISTENT_SEND;
	persistent_setup_record_t **link = &request->setup_stream->pending;
	while (*link != NULL) {
		persistent_setup_record_t *record = *link;
		if (record->words[5] == remote_type &&
		    record->words[6] == request->setup_sequence) {
			*link = record->next;
			mpiext_persistent_put_setup_record(record);
		} else {
			link = &record->next;
		}
	}
}

static int mpiext_persistent_get_setup_stream(
    persistent_request_t *request, persistent_setup_stream_t **result) {
	for (persistent_setup_stream_t *stream = setup_streams; stream;
	     stream = stream->next) {
		if (stream->comm == request->req_comm &&
		    stream->peer_rank == request->peer_rank &&
		    stream->tag == request->tag) {
			*result = stream;
			return PRISM_SUCCESS;
		}
	}

	persistent_setup_stream_t *stream = calloc(1, sizeof(*stream));
	if (stream == NULL) return MPI_ERR_NO_MEM;
	stream->comm = request->req_comm;
	stream->peer_rank = request->peer_rank;
	stream->tag = request->tag;
	stream->next = setup_streams;
	setup_streams = stream;
	*result = stream;
	return PRISM_SUCCESS;
}

static void mpiext_persistent_cleanup_setup(void) {
	while (setup_streams != NULL) {
		persistent_setup_stream_t *stream = setup_streams;
		setup_streams = stream->next;
		while (stream->pending != NULL) {
			persistent_setup_record_t *record = stream->pending;
			stream->pending = record->next;
			mpiext_persistent_put_setup_record(record);
		}
		free(stream);
	}
	free_setup_records = NULL;
	while (setup_blocks != NULL) {
		persistent_setup_block_t *block = setup_blocks;
		setup_blocks = block->next;
		free(block);
	}
}

PERSISTENT_ALWAYS_INLINE static inline void
mpiext_persistent_cleanup_request_ressources(persistent_request_t *req) {
	mpiext_persistent_forget_setup(req);
#ifdef PRISM_HAVE_XPMEM
	mpiext_persistent_xpmem_detach(&req->xpmem_data);
	if (req->xpmem_data_id != -1) xpmem_remove(req->xpmem_data_id);
	if (req->data_buffer_mr) ctx.fabric_requests--;
#endif
	if (req->data_buffer_mr) fi_close(&req->data_buffer_mr->fid);
	if (req->flag_buffer_mr) fi_close(&req->flag_buffer_mr->fid);
	free(req->bounce_buffer);
	free(req->my_rdma_info_buffer);
}

static inline void free_requests_append(request_element_t *elem) {
	elem->next = NULL;
	if (free_requests_head == NULL) {
		free_requests_head = elem;
		free_requests_tail = elem;

	} else {
		free_requests_tail->next = elem;
		free_requests_tail = elem;
	}
}

// forward declaration
static inline void mpiext_persistent_reset_request(
    persistent_request_t *request);
static inline void cleanup_request_storage(void);

static inline int init_request_storage(void) {
	request_element_t *elem = NULL;

	request_store =
	    malloc(DEFAULT_REQUEST_STORE_SIZE * sizeof(persistent_request_t));
	if (!request_store) {
		OPT_PERSISTENT_ERR("request_store alloc failed");
		return MPI_ERR_NO_MEM;
	}

	for (uint32_t i = 0; i < DEFAULT_REQUEST_STORE_SIZE; ++i) {
		request_store[i].req_state = REQ_FREE;
		request_store[i].store_index = i;
		mpiext_persistent_reset_request(&request_store[i]);
	}

	for (uint32_t i = 0; i < DEFAULT_REQUEST_STORE_SIZE; ++i) {
		elem = malloc(sizeof(request_element_t));

		if (!elem) {
			OPT_PERSISTENT_ERR("elem alloc failed");
			cleanup_request_storage();
			return MPI_ERR_NO_MEM;
		}

		elem->index = i;
		elem->next = NULL;

		free_requests_append(elem);
	}
	return PRISM_SUCCESS;
}

static inline void cleanup_request_storage(void) {
	request_element_t *elem = free_requests_head;

	while (elem != NULL) {
		request_element_t *next = elem->next;
		free(elem);
		elem = next;
	}

	free_requests_head = NULL;
	free_requests_tail = NULL;

	elem = request_element_mpool;

	while (elem != NULL) {
		request_element_t *next = elem->next;
		free(elem);
		elem = next;
	}

	request_element_mpool = NULL;

	for (uint32_t i = 0; request_store && i < DEFAULT_REQUEST_STORE_SIZE; ++i) {
		if (request_store[i].req_state == REQ_FREE) continue;

		mpiext_persistent_cleanup_request_ressources(&request_store[i]);
	}

	free(request_store);
	request_store = NULL;
}

static inline void request_element_mpool_put(request_element_t *elem) {
	elem->index = -1;
	elem->next = NULL;

	if (request_element_mpool == NULL) {
		request_element_mpool = elem;
	} else {
		// LIFO
		elem->next = request_element_mpool;
		request_element_mpool = elem;
	}
}

static inline request_element_t *request_element_mpool_get(void) {
	request_element_t *elem = request_element_mpool;
	request_element_mpool = elem->next;
	elem->next = NULL;
	return elem;
}

static inline persistent_request_t *get_persistent_request(void) {
	request_element_t *elem = free_requests_head;
	if (PERSISTENT_UNLIKELY(elem == NULL)) return NULL;
	free_requests_head = elem->next;
	if (free_requests_head == NULL) free_requests_tail = NULL;
	persistent_request_t *req = &request_store[elem->index];

	req->req_state = REQ_ACTIVE;
	req->store_index = elem->index;

	request_element_mpool_put(elem);

	return req;
}

static inline void put_persistent_request(int index) {
	request_element_t *elem = request_element_mpool_get();

	elem->index = index;

	mpiext_persistent_cleanup_request_ressources(&request_store[index]);
	mpiext_persistent_reset_request(&request_store[index]);

	request_store[index].req_state = REQ_FREE;

	free_requests_append(elem);
}

#ifdef DEBUG
static void mpiext_persistent_print_provider_info(struct fi_info *info) {
	if (NULL != info) {
		fprintf(stderr, "Provider info:\n");
		fprintf(stderr, "   %s (%s)\n", info->fabric_attr->prov_name,
			info->domain_attr->name);

		fprintf(stderr, "  capabilities: %s\n",
			fi_tostr(&info->caps, FI_TYPE_CAPS));
		fprintf(stderr, "  mode: %s\n",
			fi_tostr(&info->mode, FI_TYPE_MODE));
		if (info->mode & FI_CONTEXT) fprintf(stderr, "FI_CONTEXT\n");
		if (info->mode & FI_CONTEXT2) fprintf(stderr, "FI_CONTEXT2\n");

		struct fi_domain_attr *domain_attr = info->domain_attr;
		fprintf(stderr, "Domain attributes:\n");
		fprintf(stderr, "  threading: %s\n",
			fi_tostr(&domain_attr->threading, FI_TYPE_THREADING));
		fprintf(
		    stderr, "  data progress mode %s\n",
		    fi_tostr(&domain_attr->data_progress, FI_TYPE_PROGRESS));
		fprintf(
		    stderr, "  control progress mode %s\n",
		    fi_tostr(&domain_attr->control_progress, FI_TYPE_PROGRESS));
		fprintf(stderr, "  MR mode %s\n",
			fi_tostr(&domain_attr->mr_mode, FI_TYPE_MR_MODE));

		struct fi_tx_attr *tx_attr = info->tx_attr;
		fprintf(stderr, "Tx attributes:\n");
		fprintf(stderr, "  tx iov_limit: %ld\n", tx_attr->iov_limit);
		fprintf(stderr, "  tx rma_iov_limit: %ld\n",
			tx_attr->rma_iov_limit);
	}
}
#endif

static inline void mpiext_persistent_reset_request(
    persistent_request_t *request) {
	request->posted_ops = 0;
	request->completed_ops = 0;
	request->remote_data_addr = 0;
	request->remote_flag_addr = 0;
	request->remote_data_mkey = 0;
	request->remote_flag_mkey = 0;
	request->data_buffer_mr = NULL;
	request->flag_buffer_mr = NULL;
	request->size = 0;
	request->my_rdma_info_size = 0;
	request->data_buffer = NULL;
	request->my_rdma_info_buffer = NULL;
	request->flag_buffer = -1;
	request->tag = -1;
	request->req_comm = MPI_COMM_NULL;
	request->peer_rank = -1;
	request->peer_addr = FI_ADDR_NOTAVAIL;
	request->use_xpmem = false;
#ifdef PRISM_HAVE_XPMEM
	request->xpmem_local_signal = NULL;
	request->xpmem_remote_signal = NULL;
	request->xpmem_data_id = -1;
	request->xpmem_data.address = NULL;
	request->xpmem_remote_buffer = NULL;
	request->xpmem_data_offset = 0;
	request->xpmem_active = false;
	request->hybrid_active = false;
	request->hybrid_generation = 0;
	request->hybrid_next = NULL;
#endif
	request->init_state = CHECK_FOR_REMOTE_INFO;
	request->op_type = OP_INVALID;
	request->error = PRISM_SUCCESS;
	request->setup_stream = NULL;
	request->setup_sequence = 0;
	request->buffered = false;
	request->buffered_active = false;
	request->slot_available[0] = request->slot_available[1] = true;
	request->slot_ready[0] = request->slot_ready[1] = false;
	request->bounce_buffer = NULL;
	request->remote_size = 0;
	request->buffered_sent = 0;
	request->buffered_consumed = 0;
}

static int mpiext_persistent_world_peer(MPI_Comm comm, int rank, int *peer) {
	if (comm == MPI_COMM_WORLD) {
		if (rank < 0 || rank >= ctx.n_peers) return MPI_ERR_RANK;
		*peer = rank;
		return PRISM_SUCCESS;
	}

	int size, inter;
	int ret = PMPI_Comm_test_inter(comm, &inter);
	if (ret != MPI_SUCCESS) return ret;
	if (inter) return MPI_ERR_COMM;
	ret = PMPI_Comm_size(comm, &size);
	if (ret != MPI_SUCCESS) return ret;
	if (rank < 0 || rank >= size) return MPI_ERR_RANK;
	MPI_Group group, world;
	ret = PMPI_Comm_group(comm, &group);
	if (ret != MPI_SUCCESS) return ret;
	ret = PMPI_Comm_group(MPI_COMM_WORLD, &world);
	if (ret == MPI_SUCCESS) {
		ret = PMPI_Group_translate_ranks(group, 1, &rank, world, peer);
		PMPI_Group_free(&world);
	}
	PMPI_Group_free(&group);
	if (ret != MPI_SUCCESS) return ret;
	if (*peer == MPI_UNDEFINED) return MPI_ERR_RANK;
	return PRISM_SUCCESS;
}

int PRISM_Init(void) {
	int ret;
	struct fi_info *hints = NULL;
	struct fi_cq_attr cq_attr = {0};
	struct fi_av_attr av_attr = {0};
	char addr[64] = {0};
	size_t addr_len = sizeof(addr);
	int my_rank, world_size;
	const char *limit = getenv("PRISM_IB_EAGER_LIMIT");
	int invalid_limit = 0, any_invalid_limit;

	persistent_eager_max = PERSISTENT_EAGER_MAX;
	if (limit) {
		char *end;
		errno = 0;
		unsigned long long value = strtoull(limit, &end, 10);
		if (errno || limit[0] < '0' || limit[0] > '9' || *end || value > SIZE_MAX)
			invalid_limit = 1;
		else
			persistent_eager_max = (size_t)value;
	}
	PMPI_Allreduce(&invalid_limit, &any_invalid_limit, 1, MPI_INT, MPI_MAX,
	               MPI_COMM_WORLD);
	if (any_invalid_limit) {
		OPT_PERSISTENT_ERR("PRISM_IB_EAGER_LIMIT must be a nonnegative byte count");
		return MPI_ERR_ARG;
	}

	PMPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	PMPI_Comm_size(MPI_COMM_WORLD, &world_size);

	hints = fi_allocinfo();
	assert(hints != NULL);

	hints->ep_attr->type = FI_EP_RDM;
	hints->caps = FI_RMA | FI_WRITE | FI_REMOTE_WRITE;
	hints->domain_attr->resource_mgmt = FI_RM_ENABLED;
	hints->mode = FI_CONTEXT | FI_CONTEXT2;
	hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_ENDPOINT |
				      FI_MR_ALLOCATED | FI_MR_PROV_KEY |
				      FI_MR_VIRT_ADDR;
	hints->domain_attr->threading = FI_THREAD_DOMAIN;
	hints->domain_attr->data_progress = FI_PROGRESS_MANUAL;
	hints->addr_format = FI_FORMAT_UNSPEC;

	ret = fi_getinfo(FI_VERSION(2, 6), NULL, NULL, 0, hints, &ctx.fi);
	assert(ret == 0);
	fi_freeinfo(hints);

#ifdef DEBUG
	if (my_rank == 0) {
		mpiext_persistent_print_provider_info(ctx.fi);
	}
#endif

	ret = fi_fabric(ctx.fi->fabric_attr, &ctx.fabric, NULL);
	assert(ret == 0);

	ret = fi_domain(ctx.fabric, ctx.fi, &ctx.domain, NULL);
	assert(ret == 0);

	cq_attr.format = FI_CQ_FORMAT_DATA;
	cq_attr.wait_obj = FI_WAIT_NONE;

	ret = fi_cq_open(ctx.domain, &cq_attr, &ctx.cq, NULL);
	assert(ret == 0);

	av_attr.type = FI_AV_TABLE;
	av_attr.count = world_size;

	ctx.n_peers = world_size;

	ret = fi_av_open(ctx.domain, &av_attr, &ctx.av, NULL);
	assert(ret == 0);

	ret = fi_endpoint(ctx.domain, ctx.fi, &ctx.ep, NULL);
	assert(ret == 0);
	ret = fi_ep_bind(ctx.ep, &ctx.cq->fid,
			 FI_TRANSMIT | FI_SELECTIVE_COMPLETION | FI_RECV);
	assert(ret == 0);

	ret = fi_ep_bind(ctx.ep, &ctx.av->fid, 0);
	assert(ret == 0);

	/* Enable the endpoint: from this point data-path calls are valid. */
	ret = fi_enable(ctx.ep);
	assert(ret == 0);

	/* Exchange endpoint names in world-rank order, as in the OPA backend.
	 * Use fixed, zero-padded records so every rank has the same MPI count. */
	ret = fi_getname(&ctx.ep->fid, addr, &addr_len);
	int failed = ret != 0, any_failed;
	PMPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (any_failed) return MPI_ERR_OTHER;

	ctx.peer_addr = calloc(ctx.n_peers, sizeof(fi_addr_t));
	char *addresses = malloc((size_t)world_size * sizeof(addr));
	failed = ctx.peer_addr == NULL || addresses == NULL;
	PMPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (any_failed) {
		free(addresses);
		free(ctx.peer_addr);
		ctx.peer_addr = NULL;
		return MPI_ERR_NO_MEM;
	}
	ret = PMPI_Allgather(addr, sizeof(addr), MPI_BYTE, addresses,
	                    sizeof(addr), MPI_BYTE, MPI_COMM_WORLD);
	if (ret != MPI_SUCCESS) {
		free(addresses);
		return ret;
	}
	failed = 0;
	for (int i = 0; i < world_size; ++i) {
		ret = fi_av_insert(ctx.av, addresses + (size_t)i * sizeof(addr),
		                   1, &ctx.peer_addr[i], 0, NULL);
		if (ret != 1) failed = 1;
	}
	free(addresses);
	PMPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (any_failed) {
		OPT_PERSISTENT_ERR("fi_av_insert failed");
		return MPI_ERR_OTHER;
	}

	ctx.my_world_rank = my_rank;
	ret = init_request_storage();
	if (ret == PRISM_SUCCESS) ret = mpiext_persistent_grow_setup_pool();
	failed = ret != PRISM_SUCCESS;
	PMPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (any_failed) {
		PRISM_Finalize();
		return MPI_ERR_NO_MEM;
	}
#ifdef PRISM_HAVE_XPMEM
	ret = mpiext_persistent_xpmem_init();
	if (ret != PRISM_SUCCESS) PRISM_Finalize();
#endif
	return ret;
}

static inline int mpiext_persistent_register_memory(
    persistent_request_t *request) {
	void *registered_buffer = request->data_buffer;
	size_t registered_size = request->size;
	if (request->buffered && request->op_type == PERSISTENT_RECV) {
		if (request->size > SIZE_MAX / 2) return MPI_ERR_COUNT;
		registered_size = request->size ? 2 * request->size : 2;
		if (posix_memalign(&request->bounce_buffer, 64,
				   registered_size) != 0)
			return MPI_ERR_NO_MEM;
		registered_buffer = request->bounce_buffer;
	} else if (request->buffered && registered_size == 0) {
		registered_size = 1;
	}
	int ret = fi_mr_reg(ctx.domain, registered_buffer, registered_size,
			    FI_WRITE | FI_REMOTE_WRITE, 0, 0, 0,
			    &request->data_buffer_mr, NULL);
	if (ret < 0) {
		OPT_PERSISTENT_ERR("Data MR alloc failed");
		return MPI_ERR_OTHER;
	}
#ifdef PRISM_HAVE_XPMEM
	ctx.fabric_requests++;
#endif

	ret = fi_mr_reg(ctx.domain, &request->flag_buffer, sizeof(int),
			FI_WRITE | FI_REMOTE_WRITE, 0, 0, 0,
			&request->flag_buffer_mr, NULL);
	if (ret < 0) {
		OPT_PERSISTENT_ERR("Flag MR alloc failed");
		return MPI_ERR_OTHER;
	}

	OPT_PERSISTENT_INFO("[setup] DATA MR key (local)    : 0x%lx",
			    fi_mr_key(request->data_buffer_mr));
	OPT_PERSISTENT_INFO("[setup] DATA MR vaddr          : %p",
			    (void *)request->data_buffer);
	OPT_PERSISTENT_INFO("[setup] FLAG MR key (local)    : 0x%lx",
			    fi_mr_key(request->flag_buffer_mr));
	OPT_PERSISTENT_INFO("[setup] FLAG MR vaddr          : %p",
			    (void *)&request->flag_buffer);
	return PRISM_SUCCESS;
}

PERSISTENT_ALWAYS_INLINE static inline void mpiext_persistent_pack_rdma_info(
    persistent_request_t *request) {
	uint64_t *packed = request->my_rdma_info_buffer;
#ifdef PRISM_HAVE_XPMEM
	if (request->use_xpmem) {
		packed[0] = request->xpmem_data_offset;
		packed[1] = (uint64_t)request->xpmem_data_id;
		packed[2] = packed[3] = 0;
	} else
#endif
	{
		packed[0] = (uint64_t)(request->bounce_buffer ? request->bounce_buffer
		                                            : request->data_buffer);
		packed[1] = fi_mr_key(request->data_buffer_mr);
		packed[2] = (uint64_t)&request->flag_buffer;
		packed[3] = fi_mr_key(request->flag_buffer_mr);
	}
	packed[4] = (uint64_t)request->store_index;
	packed[5] = (uint64_t)request->op_type;
	packed[6] = request->setup_sequence;
	packed[7] = PERSISTENT_SETUP_MAGIC;
	packed[8] = request->buffered;
	packed[9] = request->size;
	packed[10] = request->use_xpmem;
#ifdef PRISM_HAVE_XPMEM
	if (request->use_xpmem && ctx.xpmem_hybrid) packed[10] = 2;
#endif
}

PERSISTENT_ALWAYS_INLINE static inline int mpiext_persistent_unpack_rdma_info(
    persistent_request_t *request, void *payload) {
	uint64_t *packed = payload;
	uint64_t transport = request->use_xpmem;
#ifdef PRISM_HAVE_XPMEM
	if (request->use_xpmem && ctx.xpmem_hybrid) transport = 2;
#endif
	if (packed[8] != (uint64_t)request->buffered ||
	    packed[10] != transport) {
		OPT_PERSISTENT_ERR("Transport and protocol must match on both peers");
		return request->error = MPI_ERR_ARG;
	}
	request->remote_size = packed[9];
	if ((request->buffered || request->use_xpmem) &&
	    (request->op_type == PERSISTENT_SEND ? request->size > request->remote_size
	                                         : request->remote_size > request->size))
		return request->error = MPI_ERR_TRUNCATE;
	if (packed[4] >= DEFAULT_REQUEST_STORE_SIZE)
		return request->error = MPI_ERR_OTHER;
	request->remote_data_addr = packed[0];
	request->remote_data_mkey = packed[1];
	request->remote_flag_addr = packed[2];
	request->remote_flag_mkey = packed[3];
	request->remote_store_index = (uint32_t)packed[4];
	return PRISM_SUCCESS;
}

static void mpiext_persistent_cleanup_module(void) {
#ifdef PRISM_HAVE_XPMEM
	mpiext_persistent_xpmem_finalize();
#endif
	if (ctx.ep) fi_close(&ctx.ep->fid);
	if (ctx.av) {
		fi_close(&ctx.av->fid);
	}
	if (ctx.cq) {
		fi_close(&ctx.cq->fid);
	}
	if (ctx.domain) {
		fi_close(&ctx.domain->fid);
	}
	if (ctx.fabric) {
		fi_close(&ctx.fabric->fid);
	}
	if (ctx.fi) {
		fi_freeinfo(ctx.fi);
	}
	free(ctx.peer_addr);
	memset(&ctx, 0, sizeof(ctx));
}

int PRISM_Finalize(void) {
	cleanup_request_storage();
	mpiext_persistent_cleanup_setup();
	mpiext_persistent_cleanup_module();
	return PRISM_SUCCESS;
}

static int mpiext_persistent_init_request(persistent_request_t *request) {
	persistent_setup_stream_t *stream;
	int ret;
#ifdef PRISM_HAVE_XPMEM
	if (request->use_xpmem)
		ret = mpiext_persistent_xpmem_export(request);
	else
#endif
		ret = mpiext_persistent_register_memory(request);
	if (ret != PRISM_SUCCESS) goto fail;
	request->my_rdma_info_size = PERSISTENT_SETUP_WORDS * sizeof(uint64_t);

	request->my_rdma_info_buffer = malloc(request->my_rdma_info_size);
	if (request->my_rdma_info_buffer == NULL) {
		ret = MPI_ERR_NO_MEM;
		goto fail;
	}

	ret = mpiext_persistent_get_setup_stream(request, &stream);
	if (ret != PRISM_SUCCESS) goto fail;
	int direction = request->op_type - PERSISTENT_SEND;
	if (stream->next_sequence[direction] == UINT64_MAX) {
		ret = MPI_ERR_OTHER;
		goto fail;
	}
	request->setup_sequence = stream->next_sequence[direction];
	mpiext_persistent_pack_rdma_info(request);

	// We assume eager protocol usage here
	ret = PMPI_Send(request->my_rdma_info_buffer,
			request->my_rdma_info_size, MPI_BYTE,
			request->peer_rank, request->tag, request->req_comm);
	if (ret != PRISM_SUCCESS) goto fail;

	stream->next_sequence[direction]++;
	request->setup_stream = stream;
	return PRISM_SUCCESS;
fail:
	put_persistent_request(request->store_index);
	return ret;
}

static inline int mpiext_persistent_request_error(
    persistent_request_t *request) {
	return ctx.error != PRISM_SUCCESS ? ctx.error : request->error;
}

PERSISTENT_ALWAYS_INLINE static inline int mpiext_persistent_progress(
    int count, struct fi_cq_data_entry cqes[]) {
	struct fi_cq_err_entry err = {0};
	persistent_request_t *request = NULL;
	ssize_t rc;

	if (PERSISTENT_UNLIKELY(ctx.error != PRISM_SUCCESS)) return ctx.error;

	rc = fi_cq_read(ctx.cq, cqes, count);

	if (rc > 0) {
		for (ssize_t i = 0; i < rc; ++i) {
			if (cqes[i].flags & FI_REMOTE_WRITE) {
				uint32_t data = (uint32_t)cqes[i].data;
				request =
				    &request_store[data &
						   PERSISTENT_CQ_INDEX_MASK];
				unsigned slot = !!(data & PERSISTENT_CQ_SLOT);
				if (request->req_state != REQ_ACTIVE ||
				    (data & ~(PERSISTENT_CQ_INDEX_MASK |
					      PERSISTENT_CQ_SLOT |
					      PERSISTENT_CQ_CREDIT)))
					return ctx.error = MPI_ERR_OTHER;
				if (data & PERSISTENT_CQ_CREDIT) {
					if (!request->buffered ||
					    request->op_type !=
						PERSISTENT_SEND ||
					    request->slot_available[slot])
						return ctx.error =
							   MPI_ERR_OTHER;
					request->slot_available[slot] = true;
				} else if (request->buffered) {
					if (request->op_type !=
						PERSISTENT_RECV ||
					    request->slot_ready[slot])
						return ctx.error =
							   MPI_ERR_OTHER;
					request->slot_ready[slot] = true;
					request->completed_ops++;
				} else {
					request->completed_ops++;
				}
			} else if (cqes[i].flags & FI_WRITE) {
				request = cqes[i].op_context;
				request->completed_ops++;
			}
		}
	}

	if (PERSISTENT_UNLIKELY(rc == -FI_EAVAIL)) {
		rc = fi_cq_readerr(ctx.cq, &err, 0);
		if (rc != 1) {
			OPT_PERSISTENT_ERR("fi_cq_readerr failed: %zd", rc);
			return ctx.error = MPI_ERR_OTHER;
		}

		OPT_PERSISTENT_ERR("CQ: %s",
				   fi_cq_strerror(ctx.cq, err.prov_errno,
						  err.err_data, NULL, 0));

		if ((err.flags & FI_WRITE) && err.op_context != NULL) {
			for (uint32_t i = 0; i < DEFAULT_REQUEST_STORE_SIZE;
			     ++i) {
				if (err.op_context == &request_store[i] &&
				    request_store[i].req_state == REQ_ACTIVE) {
					request_store[i].error = MPI_ERR_OTHER;
					return PRISM_SUCCESS;
				}
			}
		}
		return ctx.error = MPI_ERR_OTHER;
	}

	if (PERSISTENT_UNLIKELY(rc < 0 && rc != -FI_EAGAIN)) {
		OPT_PERSISTENT_ERR("fi_cq_read failed with %s",
				   fi_strerror(-rc));
		return ctx.error = MPI_ERR_OTHER;
	}
	return 0;
}

#ifdef PRISM_HAVE_XPMEM
static void mpiext_persistent_progress_hybrid(void);
#endif

static inline int mpiext_persistent_progress_request(
    persistent_request_t *request) {
#ifdef PRISM_HAVE_XPMEM
	if (ctx.hybrid_pending) mpiext_persistent_progress_hybrid();
#endif
	struct fi_cq_data_entry cqe[MPIEXT_PERSISTENT_DEFAULT_COMP];
	int ret =
	    mpiext_persistent_progress(MPIEXT_PERSISTENT_DEFAULT_COMP, cqe);
	return ret != PRISM_SUCCESS ? ret
				   : mpiext_persistent_request_error(request);
}

#ifdef PRISM_HAVE_XPMEM
static int mpiext_persistent_xpmem_wait_signal(persistent_request_t *request,
					      int expected) {
	unsigned spins = 0;
	atomic_int *signal = &request->xpmem_local_signal->value;
	for (;;) {
		int value = atomic_load_explicit(signal, memory_order_acquire);
		if (value == expected) {
			atomic_store_explicit(signal, XPMEM_IDLE, memory_order_relaxed);
			return PRISM_SUCCESS;
		}
		if (value == XPMEM_FAILED) return request->error = MPI_ERR_OTHER;
		/* Local waits can hold up unrelated requests on a manual-progress
		 * provider. Avoid polling the CQ in jobs with only XPMEM requests. */
		if ((ctx.fabric_requests || ctx.hybrid_pending) && ++spins == 64) {
			spins = 0;
			if (ctx.fabric_requests) {
				int ret = mpiext_persistent_progress_request(request);
				if (ret != PRISM_SUCCESS) return ret;
			} else {
				mpiext_persistent_progress_hybrid();
			}
		}
	}
}

static int mpiext_persistent_wait_xpmem(persistent_request_t *request) {
	if (!request->xpmem_active) return MPI_ERR_REQUEST;
	int ret = PRISM_SUCCESS;
	if (request->op_type == PERSISTENT_RECV)
		ret = mpiext_persistent_xpmem_wait_signal(request, XPMEM_COMPLETE);
	request->xpmem_active = false;
	return ret;
}
#endif

PERSISTENT_ALWAYS_INLINE static inline int
mpiext_persistent_start_data_transfer(persistent_request_t *request) {
	ssize_t ret = -1;
	void *desc = fi_mr_desc(request->data_buffer_mr);
	uint64_t flags = 0;
	unsigned slot = request->buffered ? request->buffered_sent % 2 : 0;

	struct fi_rma_iov rma_iov = {
	    .addr = request->remote_data_addr + slot * request->remote_size,
	    .len = request->size,
	    .key = request->remote_data_mkey,
	};

	struct iovec iov = {
	    .iov_base = request->data_buffer,
	    .iov_len = request->size,
	};

	struct fi_msg_rma rma_msg = {
	    .msg_iov = &iov,
	    .desc = &desc,
	    .iov_count = 1,
	    .addr = request->peer_addr,
	    .rma_iov = &rma_iov,
	    .rma_iov_count = 1,
	    .context = (void *)request,
	    .data =
		request->remote_store_index | (slot ? PERSISTENT_CQ_SLOT : 0),
	};

	flags = FI_REMOTE_CQ_DATA;

	if (request->size <= ctx.fi->tx_attr->inject_size) {
		flags |= FI_INJECT;
	} else {
		flags |= FI_COMPLETION;
	}

	do {
		ret = fi_writemsg(ctx.ep, &rma_msg, flags);
		if (ret == -FI_EAGAIN) {
			int progress_ret =
			    mpiext_persistent_progress_request(request);
			if (progress_ret != PRISM_SUCCESS) return progress_ret;
		} else if (ret < 0) {
			OPT_PERSISTENT_ERR("fi_writemsg data failed with %s",
					   fi_strerror(-ret));
			return request->error = MPI_ERR_OTHER;
		}
	} while (ret);

	if (flags & FI_COMPLETION) request->posted_ops++;
	return 0;
}

PERSISTENT_ALWAYS_INLINE static inline int
mpiext_persistent_start_flag_transfer(persistent_request_t *request) {
	ssize_t ret = -1;

	do {
		ret = fi_inject_write(ctx.ep, &request->flag_buffer,
				      sizeof(int), request->peer_addr,
				      request->remote_flag_addr,
				      request->remote_flag_mkey);
		if (ret == -FI_EAGAIN) {
			int progress_ret =
			    mpiext_persistent_progress_request(request);
			if (progress_ret != PRISM_SUCCESS) return progress_ret;
		} else if (ret < 0) {
			OPT_PERSISTENT_ERR("fi_writemsg data failed with %s",
					   fi_strerror(-ret));
			return request->error = MPI_ERR_OTHER;
		}
	} while (ret);

	return 0;
}

static inline int mpiext_persistent_start_send_core_no_sync(
    persistent_request_t *request) {
	return mpiext_persistent_start_data_transfer(request);
}

static inline int mpiext_persistent_start_send_core(
    persistent_request_t *request) {
	volatile int *flag = &request->flag_buffer;
	OPT_PERSISTENT_INFO("Waiting for RTR flag on %i from %i on addr %p\n",
			    ctx.my_world_rank, request->peer_rank,
			    &request->flag_buffer);
	while (*flag != READY_TO_RECEIVE_FLAG) {
		int ret = mpiext_persistent_progress_request(request);
		if (ret != PRISM_SUCCESS) return ret;
	}
	request->flag_buffer = 0;
	OPT_PERSISTENT_INFO("Got RTR flag\n");

	return mpiext_persistent_start_data_transfer(request);
}

static inline int mpiext_persistent_finalize_send_core(
    persistent_request_t *request) {
	while (request->posted_ops != request->completed_ops) {
		int ret = mpiext_persistent_progress_request(request);
		if (ret != PRISM_SUCCESS) return ret;
	}

	OPT_PERSISTENT_INFO("SEND OPERATION FINALIZED");
	return mpiext_persistent_request_error(request);
}

static inline int mpiext_persistent_start_recv_core_no_sync(
    persistent_request_t *request) {
	request->posted_ops++;
	return 0;
}

static inline int mpiext_persistent_start_recv_core(
    persistent_request_t *request) {
	request->flag_buffer = READY_TO_RECEIVE_FLAG;
	OPT_PERSISTENT_INFO("Sending RTR flag to %i from %i to addr 0x%lx\n",
			    request->peer_rank, ctx.my_world_rank,
			    request->remote_flag_addr);
	int ret = mpiext_persistent_start_flag_transfer(request);
	if (ret == PRISM_SUCCESS) request->posted_ops++;
	return ret;
}

static inline int mpiext_persistent_finalize_recv_core(
    persistent_request_t *request) {
	while (request->completed_ops < request->posted_ops) {
		int ret = mpiext_persistent_progress_request(request);
		if (ret != PRISM_SUCCESS) return ret;
	}
	OPT_PERSISTENT_INFO("Finalized Recv operation");
	return mpiext_persistent_request_error(request);
}

/* True if this record belongs to an initialization not yet seen locally, or
 * to a live request. Discard late metadata for freed, unstarted requests. */
static bool mpiext_persistent_setup_needed(
    persistent_setup_stream_t *stream,
    const persistent_setup_record_t *record) {
	mpiext_persistent_op_type_t local_type =
	    record->words[5] == PERSISTENT_SEND ? PERSISTENT_RECV
						: PERSISTENT_SEND;
	if (record->words[6] >=
	    stream->next_sequence[local_type - PERSISTENT_SEND])
		return true;
	for (uint32_t i = 0; i < DEFAULT_REQUEST_STORE_SIZE; ++i) {
		persistent_request_t *candidate = &request_store[i];
		if (candidate->req_state == REQ_ACTIVE &&
		    candidate->setup_stream == stream &&
		    candidate->op_type == local_type &&
		    candidate->setup_sequence == record->words[6] &&
		    candidate->init_state == CHECK_FOR_REMOTE_INFO)
			return true;
	}
	return false;
}

static int mpiext_persistent_match_setup(persistent_request_t *request) {
	persistent_setup_stream_t *stream = request->setup_stream;
	uint64_t remote_type = request->op_type == PERSISTENT_SEND
				   ? PERSISTENT_RECV
				   : PERSISTENT_SEND;
	persistent_setup_record_t **link = &stream->pending;
	while (*link != NULL) {
		persistent_setup_record_t *record = *link;
		if (record->words[5] == remote_type &&
		    record->words[6] == request->setup_sequence) {
			*link = record->next;
			int ret = mpiext_persistent_unpack_rdma_info(
			    request, record->words);
			mpiext_persistent_put_setup_record(record);
			return ret;
		}
		link = &record->next;
	}

	for (;;) {
		/* Reserve a pooled record before consuming a message so pool
		 * growth failure cannot lose another request's metadata. */
		persistent_setup_record_t *record =
		    mpiext_persistent_get_setup_record();
		if (record == NULL) return request->error = MPI_ERR_NO_MEM;
		MPI_Status status;
		int ret = PMPI_Recv(record->words, sizeof(record->words),
				    MPI_BYTE, request->peer_rank, request->tag,
				    request->req_comm, &status);
		if (ret != PRISM_SUCCESS) {
			mpiext_persistent_put_setup_record(record);
			return ctx.error = ret;
		}
		int bytes;
		ret = PMPI_Get_count(&status, MPI_BYTE, &bytes);
		if (ret != PRISM_SUCCESS || bytes != sizeof(record->words) ||
		    record->words[7] != PERSISTENT_SETUP_MAGIC ||
		    (record->words[5] != PERSISTENT_SEND &&
		     record->words[5] != PERSISTENT_RECV) ||
		    record->words[4] >= DEFAULT_REQUEST_STORE_SIZE ||
		    record->words[6] == UINT64_MAX) {
			OPT_PERSISTENT_ERR(
			    "Invalid persistent setup record from rank %d, tag "
			    "%d",
			    request->peer_rank, request->tag);
			mpiext_persistent_put_setup_record(record);
			return ctx.error = MPI_ERR_OTHER;
		}
		if (record->words[5] == remote_type &&
		    record->words[6] == request->setup_sequence) {
			ret = mpiext_persistent_unpack_rdma_info(request,
								 record->words);
			mpiext_persistent_put_setup_record(record);
			return ret;
		}
		if (mpiext_persistent_setup_needed(stream, record)) {
			record->next = stream->pending;
			stream->pending = record;
		} else {
			mpiext_persistent_put_setup_record(record);
		}
	}
}

#ifdef PRISM_HAVE_XPMEM
static int mpiext_persistent_prepare_xpmem(persistent_request_t *request) {
	if (request->init_state == READY) return PRISM_SUCCESS;
	int ret = mpiext_persistent_match_setup(request);
	if (ret != PRISM_SUCCESS) return ret;
	request->xpmem_remote_signal += request->remote_store_index;
	request->init_state = READY;
	return PRISM_SUCCESS;
}

static bool mpiext_persistent_attach_xpmem_data(persistent_request_t *request) {
	if (request->xpmem_remote_buffer) return true;
	size_t offset = request->remote_data_addr;
	size_t span;
	if (!mpiext_persistent_xpmem_span(offset, request->remote_size, &span) ||
	    !mpiext_persistent_xpmem_attach(&request->xpmem_data,
	                                    (xpmem_segid_t)request->remote_data_mkey,
	                                    span)) {
		OPT_PERSISTENT_ERR("XPMEM peer buffer attach failed");
		return false;
	}
	/* The driver requires a read-write permit for attachment. A pull
	 * only needs read access to the attached pages. */
	if (request->op_type == PERSISTENT_RECV &&
	    mprotect(request->xpmem_data.address, span, PROT_READ) != 0) {
		OPT_PERSISTENT_ERR("XPMEM source protection failed: %s", strerror(errno));
		mpiext_persistent_xpmem_detach(&request->xpmem_data);
		return false;
	}
	request->xpmem_remote_buffer = (char *)request->xpmem_data.address + offset;
	return true;
}

static int mpiext_persistent_start_xpmem(persistent_request_t *request,
					bool sync) {
	if (request->xpmem_active) return MPI_ERR_REQUEST;
	int ret = mpiext_persistent_prepare_xpmem(request);
	if (ret != PRISM_SUCCESS) return ret;

	if (request->op_type == PERSISTENT_RECV) {
		if (sync)
			atomic_store_explicit(&request->xpmem_remote_signal->value,
			                      XPMEM_READY, memory_order_release);
	} else {
		if (sync) {
			ret = mpiext_persistent_xpmem_wait_signal(request, XPMEM_READY);
			if (ret != PRISM_SUCCESS) return ret;
		}
		if (request->size) {
			if (!mpiext_persistent_attach_xpmem_data(request)) {
				atomic_store_explicit(&request->xpmem_remote_signal->value,
				                      XPMEM_FAILED, memory_order_release);
				return request->error = MPI_ERR_OTHER;
			}
			memcpy(request->xpmem_remote_buffer, request->data_buffer, request->size);
		}
		atomic_store_explicit(&request->xpmem_remote_signal->value,
		                      XPMEM_COMPLETE, memory_order_release);
	}
	request->xpmem_active = true;
	return PRISM_SUCCESS;
}

static inline atomic_ullong *mpiext_persistent_hybrid_ready(
    persistent_request_t *request) {
	prism_xpmem_signal_t *receiver = request->op_type == PERSISTENT_SEND
	    ? request->xpmem_remote_signal : request->xpmem_local_signal;
	return &receiver->hybrid_ready;
}

static int mpiext_persistent_start_hybrid(persistent_request_t *request) {
	if (request->xpmem_active ||
	    request->hybrid_generation > ULLONG_MAX - HYBRID_NEXT)
		return MPI_ERR_REQUEST;
	int ret = mpiext_persistent_prepare_xpmem(request);
	if (ret != PRISM_SUCCESS) return ret;
	unsigned long long bit = request->op_type == PERSISTENT_SEND
	    ? HYBRID_SEND_READY : HYBRID_RECV_READY;
	unsigned long long previous = atomic_fetch_or_explicit(
	    mpiext_persistent_hybrid_ready(request), bit, memory_order_acq_rel);
	if (previous == request->hybrid_generation) {
		request->hybrid_next = ctx.hybrid_pending;
		ctx.hybrid_pending = request;
	}
	request->xpmem_active = true;
	request->hybrid_active = true;
	return PRISM_SUCCESS;
}

static void mpiext_persistent_progress_hybrid(void) {
	persistent_request_t **link = &ctx.hybrid_pending;
	while (*link) {
		persistent_request_t *request = *link;
		atomic_ullong *ready = mpiext_persistent_hybrid_ready(request);
		unsigned long long expected = request->hybrid_generation | HYBRID_BOTH_READY;
		if (atomic_load_explicit(ready, memory_order_acquire) != expected) {
			link = &request->hybrid_next;
			continue;
		}
		*link = request->hybrid_next;
		request->hybrid_next = NULL;

		bool send = request->op_type == PERSISTENT_SEND;
		size_t bytes = send ? request->size : request->remote_size;
		unsigned long long completion = request->hybrid_generation + HYBRID_NEXT;
		if (bytes) {
			if (!mpiext_persistent_attach_xpmem_data(request))
				completion = ULLONG_MAX;
			else if (send)
				memcpy(request->xpmem_remote_buffer, request->data_buffer, bytes);
			else
				memcpy(request->data_buffer, request->xpmem_remote_buffer, bytes);
		}

		/* Reset election before either peer can post the next generation.
		 * Each waiter uses its own slot even if its peer frees the request. */
		atomic_store_explicit(ready, completion, memory_order_relaxed);
		atomic_store_explicit(&request->xpmem_local_signal->hybrid_completed,
		                      completion, memory_order_release);
		atomic_store_explicit(&request->xpmem_remote_signal->hybrid_completed,
		                      completion, memory_order_release);
	}
}

static int mpiext_persistent_wait_hybrid(persistent_request_t *request) {
	atomic_ullong *completed = &request->xpmem_local_signal->hybrid_completed;
	unsigned long long generation;
	unsigned spins = 0;
	int ret = PRISM_SUCCESS;
	while ((generation = atomic_load_explicit(completed, memory_order_acquire)) ==
	       request->hybrid_generation) {
		if (ctx.hybrid_pending) mpiext_persistent_progress_hybrid();
		if (ctx.fabric_requests && ++spins == 64) {
			spins = 0;
			ret = mpiext_persistent_progress_request(request);
			if (ret != PRISM_SUCCESS) return ret;
		}
	}
	request->hybrid_active = false;
	request->xpmem_active = false;
	if (generation == ULLONG_MAX) return request->error = MPI_ERR_OTHER;
	request->hybrid_generation = generation;
	return PRISM_SUCCESS;
}
#endif

PERSISTENT_ALWAYS_INLINE static inline int
mpiext_persistent_finialize_init_first_no_sync(persistent_request_t *request) {
	int ret = mpiext_persistent_match_setup(request);
	if (ret != PRISM_SUCCESS) return ret;

	request->init_state = READY;

	// Start operation after we finished init
	if (request->op_type == PERSISTENT_SEND) {
		OPT_PERSISTENT_INFO("ready send operation on %i",
				    ctx.my_world_rank);
		return mpiext_persistent_start_send_core_no_sync(request);
	} else {
		OPT_PERSISTENT_INFO("ready recv operation on %i\n",
				    ctx.my_world_rank);
		return mpiext_persistent_start_recv_core_no_sync(request);
	}
}

PERSISTENT_ALWAYS_INLINE static inline int
mpiext_persistent_finialize_init_first(persistent_request_t *request) {
	int ret = mpiext_persistent_match_setup(request);
	if (ret != PRISM_SUCCESS) return ret;

	// important: check ready state here
	request->init_state = READY;

	// Start operation after we finished init
	if (request->op_type == PERSISTENT_SEND) {
		OPT_PERSISTENT_INFO("ready send operation on %i",
				    ctx.my_world_rank);
		return mpiext_persistent_start_send_core(request);
	} else {
		OPT_PERSISTENT_INFO("ready recv operation on %i\n",
				    ctx.my_world_rank);
		return mpiext_persistent_start_recv_core(request);
	}
}

static inline bool mpiext_persistent_use_eager(size_t bytes) {
	return bytes > ctx.fi->tx_attr->inject_size &&
	       bytes <= persistent_eager_max;
}

static int mpiext_persistent_message_size(int count, MPI_Datatype datatype,
					  size_t *bytes) {
	if (count < 0) return MPI_ERR_COUNT;
	if (datatype == MPI_DATATYPE_NULL) return MPI_ERR_TYPE;
	int size;
	int ret = PMPI_Type_size(datatype, &size);
	if (ret != MPI_SUCCESS) return ret;
	if (size < 0 || (size != 0 && (size_t)count > SIZE_MAX / (size_t)size))
		return MPI_ERR_COUNT;
	*bytes = (size_t)size * (size_t)count;
	return PRISM_SUCCESS;
}

/* A separate initialization API fixes the mode before addresses are exchanged.
 * Buffered requests subsequently use the ordinary Start/Wait entry points. */
static int mpiext_persistent_init_buffered(void *buffer, int count,
					   MPI_Datatype datatype, int peer,
					   int tag, MPI_Comm comm, int world_peer,
					   mpiext_persistent_op_type_t op,
					   PRISM_Request *result) {
	if (result == NULL) return MPI_ERR_ARG;
	*result = NULL;
	if (count < 0) return MPI_ERR_COUNT;
	if (buffer == NULL) return MPI_ERR_BUFFER;
	if (datatype == MPI_DATATYPE_NULL) return MPI_ERR_TYPE;
	int size;
	MPI_Aint lb, extent;
	int ret = PMPI_Type_size(datatype, &size);
	if (ret != MPI_SUCCESS) return ret;
	ret = PMPI_Type_get_true_extent(datatype, &lb, &extent);
	if (ret != MPI_SUCCESS) return ret;
	/* PRISM uses contiguous buffers; check the layout through public MPI. */
	if (lb != 0 || extent != size) return MPI_ERR_TYPE;
	ret = PMPI_Type_get_extent(datatype, &lb, &extent);
	if (ret != MPI_SUCCESS) return ret;
	if (count > 1 && extent != size) return MPI_ERR_TYPE;
	if (size < 0 ||
	    (size != 0 && (size_t)count > SIZE_MAX / (size_t)size / 2))
		return MPI_ERR_COUNT;
	if (ctx.fi->domain_attr->cq_data_size < sizeof(uint32_t) ||
	    ctx.fi->tx_attr->inject_size < sizeof(int))
		return MPI_ERR_OTHER;

	persistent_request_t *request = get_persistent_request();
	if (request == NULL) return MPI_ERR_NO_MEM;
	request->peer_addr = ctx.peer_addr[world_peer];
	request->req_comm = comm;
	request->peer_rank = peer;
	request->tag = tag;
	request->op_type = op;
	request->buffered = true;
	request->data_buffer = buffer;
	request->size = (size_t)size * (size_t)count;
	ret = mpiext_persistent_init_request(request);
	if (ret == PRISM_SUCCESS) *result = (PRISM_Request)request;
	return ret;
}

static void mpiext_persistent_set_rendezvous_peer(persistent_request_t *request,
						 int world_peer) {
	request->peer_addr = ctx.peer_addr[world_peer];
#ifdef PRISM_HAVE_XPMEM
	if (ctx.xpmem_peers) {
		request->xpmem_remote_signal = ctx.xpmem_peers[world_peer].address;
		request->use_xpmem = request->xpmem_remote_signal != NULL;
	}
#endif
}

int PRISM_Psend_init(const void *buffer, int count, MPI_Datatype datatype,
		    int dst, int tag, MPI_Comm communicator,
		    PRISM_Request *request) {
	size_t bytes;

	assert(buffer != NULL);

	if (request == NULL) return MPI_ERR_ARG;
	*request = NULL;
	int ret = mpiext_persistent_message_size(count, datatype, &bytes);
	if (ret != MPI_SUCCESS) return ret;
	/* Choose before registering memory or advertising the receive target.
	 * Paired automatic requests must specify equal byte counts. */
	int world_peer;
	ret = mpiext_persistent_world_peer(communicator, dst, &world_peer);
	if (ret != PRISM_SUCCESS) return ret;
	if (mpiext_persistent_use_eager(bytes))
		return mpiext_persistent_init_buffered(
		    (void *)buffer, count, datatype, dst, tag, communicator,
		    world_peer, PERSISTENT_SEND, request);
	persistent_request_t *req = get_persistent_request();

	if (req == NULL) return MPI_ERR_NO_MEM;

	mpiext_persistent_set_rendezvous_peer(req, world_peer);

	req->req_comm = communicator;
	req->tag = tag;
	req->peer_rank = dst;
	req->data_buffer = (void *)buffer;
	req->op_type = PERSISTENT_SEND;

	req->size = bytes;

	OPT_PERSISTENT_INFO("[PSEND_INIT]: data buffer %p", (void *)buffer);
	ret = mpiext_persistent_init_request(req);
	if (ret == PRISM_SUCCESS) *request = (void *)req;
	return ret;
}

int PRISM_Precv_init(void *buffer, int count, MPI_Datatype datatype, int src,
		    int tag, MPI_Comm communicator, PRISM_Request *request) {
	size_t bytes;
	assert(buffer != NULL);

	if (request == NULL) return MPI_ERR_ARG;
	*request = NULL;
	int ret = mpiext_persistent_message_size(count, datatype, &bytes);
	if (ret != MPI_SUCCESS) return ret;
	int world_peer;
	ret = mpiext_persistent_world_peer(communicator, src, &world_peer);
	if (ret != PRISM_SUCCESS) return ret;
	if (mpiext_persistent_use_eager(bytes))
		return mpiext_persistent_init_buffered(
		    (void *)buffer, count, datatype, src, tag, communicator,
		    world_peer, PERSISTENT_RECV, request);

	persistent_request_t *req = get_persistent_request();

	if (req == NULL) return MPI_ERR_NO_MEM;

	mpiext_persistent_set_rendezvous_peer(req, world_peer);

	req->req_comm = communicator;
	req->tag = tag;
	req->peer_rank = src;
	req->data_buffer = buffer;
	req->op_type = PERSISTENT_RECV;

	req->size = bytes;

	OPT_PERSISTENT_INFO("[PRECV_INIT]: data buffer %p", (void *)buffer);
	ret = mpiext_persistent_init_request(req);
	if (ret == PRISM_SUCCESS) *request = (void *)req;
	return ret;
}



static int mpiext_persistent_start_buffered(persistent_request_t *request) {
	if (request->buffered_active) return MPI_ERR_REQUEST;
	if (request->init_state != READY) {
		int ret = mpiext_persistent_match_setup(request);
		if (ret != PRISM_SUCCESS) return ret;
		request->init_state = READY;
	}
	if (request->op_type == PERSISTENT_SEND) {
		unsigned slot = request->buffered_sent % 2;
		/* Two initially free slots. Only a full ring waits for a
		 * consumed-slot CQ event; never poll a remotely written ready
		 * flag. */
		while (!request->slot_available[slot]) {
			int ret = mpiext_persistent_progress_request(request);
			if (ret != PRISM_SUCCESS) return ret;
		}
		request->slot_available[slot] = false;
		int ret = mpiext_persistent_start_data_transfer(request);
		if (ret != PRISM_SUCCESS) {
			request->slot_available[slot] = true;
			return ret;
		}
		request->buffered_sent++;
	} else {
		request->posted_ops++;
	}
	request->buffered_active = true;
	return PRISM_SUCCESS;
}

static int mpiext_persistent_wait_buffered(persistent_request_t *request) {
	if (!request->buffered_active) return PRISM_SUCCESS;
	if (request->op_type == PERSISTENT_SEND) {
		int ret = mpiext_persistent_finalize_send_core(request);
		if (ret != PRISM_SUCCESS) return ret;
	} else {
		unsigned slot = request->buffered_consumed % 2;
		while (!request->slot_ready[slot]) {
			int ret = mpiext_persistent_progress_request(request);
			if (ret != PRISM_SUCCESS) return ret;
		}
		memcpy(request->data_buffer,
		       (char *)request->bounce_buffer + slot * request->size,
		       request->remote_size);
		request->slot_ready[slot] = false;
		uint32_t data = request->remote_store_index |
				PERSISTENT_CQ_CREDIT |
				(slot ? PERSISTENT_CQ_SLOT : 0);
		for (;;) {
			/* The payload is only an RMA sink. The sender consumes
			 * the CQ credit, not this memory value. Injection
			 * copies it immediately. */
			ssize_t ret = fi_inject_writedata(
			    ctx.ep, &request->flag_buffer, sizeof(int), data,
			    request->peer_addr, request->remote_flag_addr,
			    request->remote_flag_mkey);
			if (ret == 0) break;
			if (ret != -FI_EAGAIN) {
				OPT_PERSISTENT_ERR(
				    "Buffered credit write failed: %s",
				    fi_strerror(-ret));
				return request->error = MPI_ERR_OTHER;
			}
			int progress_ret =
			    mpiext_persistent_progress_request(request);
			if (progress_ret != PRISM_SUCCESS) return progress_ret;
		}
		request->buffered_consumed++;
	}
	request->buffered_active = false;
	return PRISM_SUCCESS;
}

static int mpiext_persistent_start_send_internal_no_sync(
    persistent_request_t *request) {
	if (PERSISTENT_LIKELY(request->init_state == READY))
		return mpiext_persistent_start_send_core_no_sync(request);
	else {
		return mpiext_persistent_finialize_init_first_no_sync(request);
	}
}

static int mpiext_persistent_start_recv_internal_no_sync(
    persistent_request_t *request) {
	if (PERSISTENT_LIKELY(request->init_state == READY))
		return mpiext_persistent_start_recv_core_no_sync(request);
	else {
		return mpiext_persistent_finialize_init_first_no_sync(request);
	}
}

static int mpiext_persistent_start_send_internal(
    persistent_request_t *request) {
	if (PERSISTENT_LIKELY(request->init_state == READY))
		return mpiext_persistent_start_send_core(request);
	else {
		return mpiext_persistent_finialize_init_first(request);
	}
}

static int mpiext_persistent_start_recv_internal(
    persistent_request_t *request) {
	if (PERSISTENT_LIKELY(request->init_state == READY))
		return mpiext_persistent_start_recv_core(request);
	else {
		return mpiext_persistent_finialize_init_first(request);
	}
}

static int mpiext_persistent_start_internal(persistent_request_t *request) {
	int ret = mpiext_persistent_request_error(request);
	if (PERSISTENT_UNLIKELY(ret != PRISM_SUCCESS)) return ret;
	if (request->buffered) return mpiext_persistent_start_buffered(request);
#ifdef PRISM_HAVE_XPMEM
	if (request->use_xpmem) {
		if (ctx.xpmem_hybrid) return mpiext_persistent_start_hybrid(request);
		return mpiext_persistent_start_xpmem(request, true);
	}
#endif
	if (request->op_type == PERSISTENT_SEND)
		return mpiext_persistent_start_send_internal(request);
	else
		return mpiext_persistent_start_recv_internal(request);
}

static int mpiext_persistent_start_internal_no_sync(
    persistent_request_t *request) {
	int ret = mpiext_persistent_request_error(request);
	if (PERSISTENT_UNLIKELY(ret != PRISM_SUCCESS)) return ret;
	if (request->buffered) return mpiext_persistent_start_buffered(request);
#ifdef PRISM_HAVE_XPMEM
	if (request->use_xpmem) return mpiext_persistent_start_xpmem(request, false);
#endif
	if (request->op_type == PERSISTENT_SEND)
		return mpiext_persistent_start_send_internal_no_sync(request);
	else
		return mpiext_persistent_start_recv_internal_no_sync(request);
}

int PRISM_Start_no_sync(PRISM_Request *request) {
	return mpiext_persistent_start_internal_no_sync(
	    (persistent_request_t *)*request);
}

int PRISM_Startall_no_sync(int count, PRISM_Request request_array[]) {
	int ret = PRISM_ERROR;

	for (int i = 0; i < count; i++) {
		ret = mpiext_persistent_start_internal_no_sync(
		    (persistent_request_t *)*(request_array + i));
		if (PERSISTENT_UNLIKELY(PRISM_SUCCESS != ret)) {
			return ret;
		}
	}
	return PRISM_SUCCESS;
}

int PRISM_Start(PRISM_Request *request) {
	int ret = mpiext_persistent_start_internal(
	    (persistent_request_t *)*request);
#ifdef PRISM_HAVE_XPMEM
	if (ctx.hybrid_pending) mpiext_persistent_progress_hybrid();
#endif
	return ret;
}

int PRISM_Startall(int count, PRISM_Request request_array[]) {
	int ret = PRISM_ERROR;

	for (int i = 0; i < count; i++) {
		if (!request_array[i]) continue;
		ret = mpiext_persistent_start_internal(
		    (persistent_request_t *)*(request_array + i));

		if (PERSISTENT_UNLIKELY(PRISM_SUCCESS != ret)) {
			return ret;
		}
	}
#ifdef PRISM_HAVE_XPMEM
	if (ctx.hybrid_pending) mpiext_persistent_progress_hybrid();
#endif
	return PRISM_SUCCESS;
}

static int mpiext_persistent_wait_internal(persistent_request_t *request) {
#ifdef PRISM_HAVE_XPMEM
	if (ctx.hybrid_pending) mpiext_persistent_progress_hybrid();
#endif
	int ret = mpiext_persistent_request_error(request);
	if (PERSISTENT_UNLIKELY(ret != PRISM_SUCCESS)) return ret;
	if (request->buffered) return mpiext_persistent_wait_buffered(request);
#ifdef PRISM_HAVE_XPMEM
	if (request->hybrid_active) return mpiext_persistent_wait_hybrid(request);
	if (request->use_xpmem) return mpiext_persistent_wait_xpmem(request);
#endif
	if (request->op_type == PERSISTENT_SEND)
		return mpiext_persistent_finalize_send_core(request);
	else
		return mpiext_persistent_finalize_recv_core(request);
}

int PRISM_Wait(PRISM_Request *request, MPI_Status *status) {
	(void)status;
	return mpiext_persistent_wait_internal(
	    (persistent_request_t *)*request);
}

int PRISM_Waitall(int count, PRISM_Request request_array[],
		 MPI_Status status_array[]) {
	(void)status_array;
	int ret = PRISM_ERROR;

	for (int i = 0; i < count; i++) {
		if (!request_array[i]) continue;
		ret = mpiext_persistent_wait_internal(
		    (persistent_request_t *)*(request_array + i));
		if (PERSISTENT_UNLIKELY(PRISM_SUCCESS != ret)) {
			return ret;
		}
	}
	return PRISM_SUCCESS;
}

int PRISM_Prequest_free(PRISM_Request *request) {
	if (request == NULL) return PRISM_SUCCESS;

	persistent_request_t *req = (persistent_request_t *)*request;
	if (req == NULL) return PRISM_SUCCESS;
#ifdef PRISM_HAVE_XPMEM
	if (req->xpmem_active) return MPI_ERR_REQUEST;
#endif

	if (req->buffered) {
		if (req->buffered_active) return MPI_ERR_REQUEST;
		/* Keep the credit destination registered until every accepted
		 * write has been consumed. Local send completion alone is
		 * insufficient. */
		if (req->op_type == PERSISTENT_SEND) {
			while (!req->slot_available[0] ||
			       !req->slot_available[1]) {
				int ret =
				    mpiext_persistent_progress_request(req);
				if (ret != PRISM_SUCCESS) return ret;
			}
		}
	}

	put_persistent_request(req->store_index);

	*request = NULL;

	return PRISM_SUCCESS;
}
