#include "pdc_tf_builtin_common.h"

#ifdef ENABLE_TF_ENCRYPTION
#include "pdc_tf_encryption.h"

#include <enc_context.h>
#include <errno.h>
#include <unistd.h>

enum { EW_NONCE_BYTES = 12, EW_TAG_BYTES = 16, EW_OVERHEAD = EW_NONCE_BYTES + EW_TAG_BYTES };

static enc_ctx *
ew_cipher_open(const char *params)
{
    enc_suite suite;
    if (params && strcmp(params, "gcrypt,aes256") == 0)
        suite = ENC_SUITE_AES_256_GCM;
    else if (params && strcmp(params, "gcrypt,chacha20") == 0)
        suite = ENC_SUITE_CHACHA20_POLY1305;
    else {
        LOG_ERROR("Expected gcrypt,aes256 or gcrypt,chacha20\n");
        return NULL;
    }

    unsigned char key[PDC_TF_KEY_BYTES];
    if (!load_encryption_key("PDC_TF_EW_KEY", key))
        return NULL;

    enc_ctx    *cipher;
    enc_status  status = enc_ctx_create(enc_lib_gcrypt, suite, key, sizeof(key), &cipher);
    clear_encryption_key(key);
    if (status != ENC_OK)
        LOG_ERROR("Libgcrypt cipher setup failed (enc_wrapper status %d)\n", status);
    return cipher;
}

bool
pdc_tf_builtin_ew_encrypt(pdc_tf_internal_param *internal_param, char *params_str, void **region_data,
                          pdc_tf_region_t input_region, pdc_tf_region_t *output_region)
{
    size_t plaintext_len;
    if (!encryption_region_bytes(&input_region, &plaintext_len) || plaintext_len > SIZE_MAX - EW_OVERHEAD)
        return false;

    size_t         ciphertext_len = plaintext_len + EW_OVERHEAD;
    unsigned char *ciphertext     = malloc(ciphertext_len);
    if (!ciphertext)
        return false;

    /* Store nonce, encrypted bytes, then authentication tag. */
    if (getentropy(ciphertext, EW_NONCE_BYTES) != 0) {
        LOG_ERROR("Libgcrypt encryption failed to generate a nonce: %s\n", strerror(errno));
        free(ciphertext);
        return false;
    }
    enc_ctx *cipher = ew_cipher_open(params_str);
    if (!cipher) {
        free(ciphertext);
        return false;
    }
    enc_status status = enc_ctx_seal(cipher, ciphertext, EW_NONCE_BYTES, NULL, 0, *region_data,
                                     plaintext_len, ciphertext + EW_NONCE_BYTES, plaintext_len,
                                     ciphertext + EW_NONCE_BYTES + plaintext_len, EW_TAG_BYTES);
    enc_ctx_destroy(cipher);

    if (status != ENC_OK)
        LOG_ERROR("Libgcrypt encryption failed (enc_wrapper status %d)\n", status);
    if (status != ENC_OK || !save_encryption_region(internal_param, "ew_encrypt", &input_region)) {
        free(ciphertext);
        return false;
    }

    *output_region = (pdc_tf_region_t){.ndim = 1, .pdc_var_type = PDC_CHAR, .size = {ciphertext_len}};
    *region_data   = ciphertext;
    return true;
}

bool
pdc_tf_builtin_ew_decrypt(pdc_tf_internal_param *internal_param, char *params_str, void **region_data,
                          pdc_tf_region_t input_region, pdc_tf_region_t *output_region)
{
    pdc_tf_region_t original_region;
    size_t          plaintext_len;
    if (!load_encryption_region(internal_param, "ew_encrypt", &original_region, &plaintext_len))
        return false;

    if (input_region.ndim != 1 || input_region.pdc_var_type != PDC_CHAR ||
        input_region.size[0] < EW_OVERHEAD || input_region.size[0] - EW_OVERHEAD != plaintext_len) {
        LOG_ERROR("Invalid Libgcrypt ciphertext size or region type\n");
        return false;
    }

    unsigned char *plaintext = malloc(plaintext_len);
    if (!plaintext)
        return false;

    enc_ctx *cipher = ew_cipher_open(params_str);
    if (!cipher) {
        free(plaintext);
        return false;
    }

    const unsigned char *ciphertext = *region_data;
    enc_status status = enc_ctx_open(cipher, ciphertext, EW_NONCE_BYTES, NULL, 0,
                                    ciphertext + EW_NONCE_BYTES, plaintext_len,
                                    ciphertext + EW_NONCE_BYTES + plaintext_len, EW_TAG_BYTES,
                                    plaintext, plaintext_len);
    enc_ctx_destroy(cipher);

    if (status != ENC_OK) {
        LOG_ERROR("Libgcrypt decryption failed (enc_wrapper status %d)\n", status);
        free(plaintext);
        return false;
    }

    *output_region = original_region;
    *region_data   = plaintext;
    return true;
}

#endif
