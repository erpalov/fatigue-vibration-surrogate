function h = fp_file_md5(fname)
% FP_FILE_MD5 - MD5 hash of a file (Java MessageDigest); '' if it failed.
    h = '';
    try
        md = java.security.MessageDigest.getInstance('MD5');
        fid = fopen(fname, 'r');
        if fid < 0, return; end
        while true
            [buf, n] = fread(fid, 2^20, '*uint8');
            if n == 0, break; end
            md.update(buf);
        end
        fclose(fid);
        d = typecast(md.digest(), 'uint8');
        h = lower(reshape(dec2hex(d, 2)', 1, []));
    catch
        h = '';
    end
end
