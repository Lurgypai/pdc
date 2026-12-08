#include "pdc_tf_builtin_common.h"

#ifdef ENABLE_TF_SECRET_BOX_ENCRYPTION
#include "pdc_tf_encryption.h"

#include <sodium.h>

enum { SECRET_BOX_OVERHEAD = crypto_secretbox_NONCEBYTES + crypto_secretbox_MACBYTES };

bool
pdc_tf_builtin_encrypt(pdc_tf_internal_param *internal_param, char *params_str, void **region_data,
                       pdc_tf_region_t input_region, pdc_tf_region_t *output_region)
{
    size_t plaintext_len;
    if (!encryption_region_bytes(&input_region, &plaintext_len) ||
        plaintext_len > SIZE_MAX - SECRET_BOX_OVERHEAD || plaintext_len > crypto_secretbox_MESSAGEBYTES_MAX ||
        sodium_init() < 0)
        return false;

    size_t         ciphertext_len = plaintext_len + SECRET_BOX_OVERHEAD;
    unsigned char *ciphertext     = malloc(ciphertext_len);
    if (!ciphertext)
        return false;

    unsigned char key[PDC_TF_KEY_BYTES];
    if (!load_encryption_key("PDC_TF_SECRET_BOX_KEY", key)) {
        free(ciphertext);
        return false;
    }

    /* Store the nonce before the authenticated ciphertext. */
    randombytes_buf(ciphertext, crypto_secretbox_NONCEBYTES);
    int status = crypto_secretbox_easy(ciphertext + crypto_secretbox_NONCEBYTES, *region_data, plaintext_len,
                                       ciphertext, key);
    clear_encryption_key(key);
    if (status != 0 || !save_encryption_region(internal_param, "secret_box_encrypt", &input_region)) {
        LOG_ERROR("Secret Box encryption failed\n");
        free(ciphertext);
        return false;
    }

    *output_region = (pdc_tf_region_t){.ndim = 1, .pdc_var_type = PDC_CHAR, .size = {ciphertext_len}};
    *region_data   = ciphertext;
    return true;
}

bool
pdc_tf_builtin_decrypt(pdc_tf_internal_param *internal_param, char *params_str, void **region_data,
                       pdc_tf_region_t input_region, pdc_tf_region_t *output_region)
{
    pdc_tf_region_t original_region;
    size_t          plaintext_len;
    if (!load_encryption_region(internal_param, "secret_box_encrypt", &original_region, &plaintext_len) ||
        plaintext_len > crypto_secretbox_MESSAGEBYTES_MAX || sodium_init() < 0)
        return false;

    const unsigned char *ciphertext = *region_data;
    const unsigned char *nonce      = ciphertext;
    unsigned char        key[PDC_TF_KEY_BYTES];
    unsigned char        legacy_nonce[crypto_secretbox_NONCEBYTES] = {0};
    uint64_t             ciphertext_len                            = input_region.size[0];

    if (input_region.ndim != 1 || input_region.pdc_var_type != PDC_CHAR || ciphertext_len > SIZE_MAX ||
        ciphertext_len < plaintext_len) {
        LOG_ERROR("Invalid Secret Box ciphertext region\n");
        return false;
    }

    size_t overhead = (size_t)ciphertext_len - plaintext_len;
    if (overhead == SECRET_BOX_OVERHEAD) {
        if (!load_encryption_key("PDC_TF_SECRET_BOX_KEY", key))
            return false;
        ciphertext += crypto_secretbox_NONCEBYTES;
    }
    else {
        const char *legacy = getenv("PDC_TF_SECRET_BOX_ALLOW_LEGACY");
        if (overhead != crypto_secretbox_MACBYTES || !legacy || strcmp(legacy, "1") != 0) {
            LOG_ERROR("Invalid or legacy Secret Box ciphertext format\n");
            return false;
        }
        nonce = legacy_nonce;
        memset(key, 0, sizeof(key));
    }

    unsigned char *plaintext = malloc(plaintext_len);
    if (!plaintext) {
        clear_encryption_key(key);
        return false;
    }

    int status = crypto_secretbox_open_easy(plaintext, ciphertext, plaintext_len + crypto_secretbox_MACBYTES,
                                            nonce, key);
    clear_encryption_key(key);
    if (status != 0) {
        LOG_ERROR("Secret Box ciphertext authentication failed\n");
        free(plaintext);
        return false;
    }

    *output_region = original_region;
    *region_data   = plaintext;
    return true;
}

#endif
