#include <stdint.h>

#include "pdc_tf_builtin_common.h"
#include "pdc_client_server_common.h"
#include "pdc_tf_common.h"
#include "pdc_tf_user.h"
#include "pdc_logger.h"

#ifdef ENABLE_TF_ENCRYPTION
// #include <sodium.h>
#include <enc_wrapper.h>
#include <string.h>

typedef struct encrypt_params_t {
    pdc_tf_region_t unencrypted_region;
} encrypt_params_t;

static inline bool parse_params(char* params_str, enc_config* conf) {
    // copy because we mutate with strsep
    char* params = strdup(params_str);
    char *cursor = params;
    
    // parse lib
    char *token = strsep(&cursor, ",");
    if(token == NULL) {
        LOG_ERROR("Missing library param, expected \"<lib>,<alg>\"\n");
        free(params);
        return false;
    }
    if(strcmp(token, "gcrypt") == 0) {
        conf->lib = enc_lib_gcrypt;
    }
    else {
        LOG_ERROR("Invalid library param, expected \"<lib>,<alg>\"\n");
        free(params);
        return false;
    }

    // parse alg
    token = strsep(&cursor, ",");
    if(token == NULL) {
        LOG_ERROR("Missing alg param, expected \"<lib>,<alg>\"\n");
        free(params);
        return false;
    }
    if(strcmp(token, "aes256") == 0) {
        conf->alg = aes256;
    } 
    else if (strcmp(token, "chacha20") == 0) {
        conf->alg = chacha20;
    }
    else {
        LOG_ERROR("Invalid alg param, expected \"<lib>,<alg>\"\n");
        free(params);
        return false;
    }

    free(params);
    return true;
}

bool
pdc_tf_builtin_ew_encrypt(pdc_tf_internal_param *internal_param, char *params_str, void **region_data,
                       pdc_tf_region_t input_region, pdc_tf_region_t *output_region)
{
    LOG_DEBUG("pdc_tf_builtin_ew_encrypt called\n");
    PDCtf_log_pdc_region_t(input_region);

    enc_config conf = {
        .lib = enc_lib_dummy,
        .alg = aes256
    };

    if(!parse_params(params_str, &conf)) return false;

    enc_load_config(conf);

    char *key, *nonce;
    size_t key_size, nonce_size;
    key_size = enc_get_key_size();
    nonce_size = enc_get_nonce_size();

    key = calloc(key_size, 1);
    nonce = enc_make_nonce();

    size_t plaintext_len = PDCtf_get_pdc_region_t_bytes(input_region);
    size_t ciphertext_len = plaintext_len + nonce_size;
    char *ciphertext     = malloc(ciphertext_len);
    if (!ciphertext) {
        LOG_ERROR("Failed to allocate ciphertext buffer\n");
        free(nonce);
        free(key);
        return false;
    }

    enc_set_nonce(nonce, nonce_size);
    enc_encrypt((char*)*region_data, plaintext_len, ciphertext, plaintext_len);
    memcpy(ciphertext + plaintext_len, nonce, nonce_size);

    output_region->ndim         = 1;
    output_region->pdc_var_type = PDC_CHAR;
    output_region->size[0]      = ciphertext_len;
    
    encrypt_params_t *out_params = (encrypt_params_t *)malloc(sizeof(encrypt_params_t));
    PDCtf_copy_tf_region_t(&input_region, &out_params->unencrypted_region);
    SET_FUNC_PARAMS("ew_encrypt", PDC_TF_CPU_DEVICE, out_params, sizeof(encrypt_params_t));

    *region_data = ciphertext;
    LOG_DEBUG("Encryption succeeded, ciphertext length: %zu bytes\n", ciphertext_len);

    free(nonce);
    free(key);

    return true;
}

bool
pdc_tf_builtin_ew_decrypt(pdc_tf_internal_param *internal_param, char *params_str, void **region_data,
                       pdc_tf_region_t input_region, pdc_tf_region_t *output_region)
{
    LOG_DEBUG("pdc_tf_builtin_ew_decrypt called\n");
    PDCtf_log_pdc_region_t(input_region);

    enc_config conf = {
        .alg = aes256,
        .lib = enc_lib_dummy
    };

    if(!parse_params(params_str, &conf)) return false;

    enc_load_config(conf);

    char *key, *nonce;
    size_t key_size, nonce_size;
    key_size = enc_get_key_size();
    nonce_size = enc_get_nonce_size();

    key = calloc(key_size, 1);
    nonce = malloc(nonce_size);

    size_t ciphertext_len = PDCtf_get_pdc_region_t_bytes(input_region);

    encrypt_params_t *in_params;
    uint64_t          in_params_size;
    GET_FUNC_PARAMS("ew_encrypt", PDC_TF_CPU_DEVICE, (void **)&in_params, &in_params_size);

    if (ciphertext_len < nonce_size) {
        LOG_ERROR("Ciphertext too short\n");
        free(nonce);
        free(key);
        return false;
    }

    size_t plaintext_len = PDC_get_region_desc_size_bytes(
        in_params->unencrypted_region.size, PDC_get_var_type_size(in_params->unencrypted_region.pdc_var_type),
        in_params->unencrypted_region.ndim);

    unsigned char *plaintext = malloc(plaintext_len);
    if (!plaintext) {
        LOG_ERROR("Failed to allocate plaintext buffer\n");
        free(nonce);
        free(key);
        return false;
    }

    memcpy(nonce, (char*)*region_data + plaintext_len, nonce_size);
    enc_set_nonce(nonce, nonce_size);
    enc_decrypt((char*)*region_data, plaintext_len, plaintext, plaintext_len);

    PDCtf_copy_tf_region_t(&in_params->unencrypted_region, output_region);
    *region_data = plaintext;

    free(nonce);
    free(key);
    LOG_DEBUG("Decryption succeeded, plaintext length: %zu bytes\n", plaintext_len);
    return true;
}

#endif // ENABLE_TF_ENCRYPTION
