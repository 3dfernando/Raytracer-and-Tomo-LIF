clear; clc; close all;

OriginFolder = 'Y:\EXPERIMENT-FISHTANK\03 - Tomography Algorithm Development\01 - Raytracing\10 - Gitlab\Glowbox_Raytracing_PIV\00 - ParticleImages\20000 Particles';

Pattern = 'Render_Frame_<frame_orig>_Camera_<camera_orig>.bmp';
Pattern_Dest = 'Camera_<frame>_<image>.bmp';

%First creates the folder if not already there
TargetFolder = fullfile(OriginFolder,'Originals_Doubled_Continuous');
if ~exist(TargetFolder,'dir')
    mkdir(TargetFolder)
end

N=10;

for img=1:N    
    for c=1:4
        f_orig_a=img;

        File_Orig_a{c}=strrep(Pattern, '<frame_orig>', num2str(f_orig_a));
        File_Orig_a{c}=strrep(File_Orig_a{c},'<camera_orig>',num2str(c-1));

        File_Dest_a{c}=strrep(Pattern_Dest,'<frame>', [num2str(c) 'a']);
        File_Dest_a{c}=strrep(File_Dest_a{c},'<image>',num2str(img));
    end

    I1a=double(imread(fullfile(OriginFolder,File_Orig_a{1})));
    I2a=double(imread(fullfile(OriginFolder,File_Orig_a{2})));
    I1a_out=uint8((I1a+I2a)/2); I2a_out=uint8((I1a+I2a)/2);
    imwrite(I1a_out,fullfile(TargetFolder,File_Dest_a{1}));
    imwrite(I2a_out,fullfile(TargetFolder,File_Dest_a{2}));

    I3a=double(imread(fullfile(OriginFolder,File_Orig_a{3})));
    I4a=double(imread(fullfile(OriginFolder,File_Orig_a{4})));
    I3a_out=uint8((I3a+I4a)/2); I4a_out=uint8((I3a+I4a)/2);
    imwrite(I3a_out,fullfile(TargetFolder,File_Dest_a{3}));
    imwrite(I4a_out,fullfile(TargetFolder,File_Dest_a{4}));

    disp(img)
end




