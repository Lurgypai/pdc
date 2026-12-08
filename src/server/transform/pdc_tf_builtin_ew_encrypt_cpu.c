#include "pdc_tf_builtin_common.h"

#ifdef ENABLE_TF_ENCRYPTION
#include "pdc_tf_encryption.h"

#include <gcrypt.h>
#include <pthread.h>

enum { EW_NONCE_BYTES = 12, EW_TAG_BYTES = 16, EW_OVERHEAD = EW_NONCE_BYTES + EW_TAG_BYTES };

static pthread_once_t gcrypt_init_once = PTHREAD_ONCE_INIT;
static bool           gcrypt_ready;

static void
init_gcrypt(void)
{
    gcrypt_ready = gcry_check_version(NULL) != NULL;
}

static bool
ew_cipher_open(const char *params, gcry_cipher_hd_t *cipher)
{
    int algorithm, mode;
    if (params && strcmp(params, "gcrypt,aes256") == 0) {
        algorithm = GCRY_CIPHER_AES256;
        mode      = GCRY_CIPHER_MODE_GCM;
    }
    else if (params && strcmp(params, "gcrypt,chacha20") == 0) {
        algorithm = GCRY_CIPHER_CHACHA20;
        mode      = GCRY_CIPHER_MODE_POLY1305;
    }
    else {
        LOG_ERROR("Expected gcrypt,aes256 or gcrypt,chacha20\n");
        return false;
    }

    if (pthread_once(&gcrypt_init_once, init_gcrypt) != 0 || !gcrypt_ready) {
        LOG_ERROR("Libgcrypt initialization failed\n");
        return false;
    }

    unsigned char key[PDC_TF_KEY_BYTES];
    if (!load_encryption_key("PDC_TF_EW_KEY", key))
        return false;

    gcry_error_t error = gcry_cipher_open(cipher, algorithm, mode, 0);
    if (!error) {
        error = gcry_cipher_setkey(*cipher, key, sizeof(key));
        if (error)
            gcry_cipher_close(*cipher);
    }
    clear_encryption_key(key);
    if (error)
        LOG_ERROR("Libgcrypt cipher setup failed: %s\n", gcry_strerror(error));

    return error == 0;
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

    gcry_cipher_hd_t cipher;
    if (!ew_cipher_open(params_str, &cipher)) {
        free(ciphertext);
        return false;
    }

    /* Store nonce, encrypted bytes, then authentication tag. */
    gcry_randomize(ciphertext, EW_NONCE_BYTES, GCRY_STRONG_RANDOM);
    gcry_error_t error = gcry_cipher_setiv(cipher, ciphertext, EW_NONCE_BYTES);
    if (!error)
        error = gcry_cipher_encrypt(cipher, ciphertext + EW_NONCE_BYTES, plaintext_len, *region_data,
                                    plaintext_len);
    if (!error)
        error = gcry_cipher_gettag(cipher, ciphertext + EW_NONCE_BYTES + plaintext_len, EW_TAG_BYTES);
    gcry_cipher_close(cipher);

    if (error)
        LOG_ERROR("Libgcrypt encryption failed: %s\n", gcry_strerror(error));
    if (error || !save_encryption_region(internal_param, "ew_encrypt", &input_region)) {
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

    gcry_cipher_hd_t cipher;
    if (!ew_cipher_open(params_str, &cipher)) {
        free(plaintext);
        return false;
    }

    const unsigned char *ciphertext = *region_data;
    gcry_error_t         error      = gcry_cipher_setiv(cipher, ciphertext, EW_NONCE_BYTES);
    if (!error)
        error =
            gcry_cipher_decrypt(cipher, plaintext, plaintext_len, ciphertext + EW_NONCE_BYTES, plaintext_len);
    if (!error)
        error = gcry_cipher_checktag(cipher, ciphertext + EW_NONCE_BYTES + plaintext_len, EW_TAG_BYTES);
    gcry_cipher_close(cipher);

    if (error) {
        LOG_ERROR("Libgcrypt decryption failed: %s\n", gcry_strerror(error));
        free(plaintext);
        return false;
    }

    *output_region = original_region;
    *region_data   = plaintext;
    return true;
}

#endif
